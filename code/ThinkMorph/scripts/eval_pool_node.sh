#!/usr/bin/env bash
# pass@k evaluation of one or more checkpoints on one machine with resident model
# workers (scripts/run_adaeval_vstar_pool.py, which describes the plan file). Each
# GPU hosts PASSK_WORKERS_PER_GPU workers; a worker loads one checkpoint once and
# then evaluates units of a few questions of any sample of that checkpoint.
#
# Needs PASSK_CODE_ROOT (the code/ directory), PASSK_PLAN, PASSK_LOG_DIR and
# PASSK_BASE_MODEL. scripts/eval.sh is the simpler pass@1 entry point.
#
# PASSK_TASK picks the benchmark and its protocol:
#   vstar (default)  V*, four_mode_0917, Crop only, no Point backend;
#   vsp              AdaEval-VSP (navigation 600 + verify 500) for Frozen Lake
#                    10-01 checkpoints: frozen_lake_1001, Point and Draw2DPath,
#                    neutral question wording. One Molmo Point worker runs on
#                    the first GPU and serves every worker over 127.0.0.1; that
#                    GPU then hosts a single evaluation worker. Draw2DPath runs
#                    inside the workers.
#   unimmmu_maze     Uni-MMMU Maze (150) for Frozen Lake 10-01 checkpoints: the vsp protocol, tools and Point
#                    worker, the moves asked as the 10-01 corpus writes them, scored as ThinkMorph-Pro does (the
#                    whole path, and the share of steps right; tool_server/unimmmu_eval.py). Reads
#                    ADAEVAL_UNIMMMU_MAZE_DATASET (default: the pinned revision in the local Hugging Face cache).
#   vispuzzle,       VisPuzzle (400), BLINK Jigsaw (150) or Uni-MMMU Jigsaw (150)
#   jigsaw_blink,    for Jigsaw 10-06 checkpoints: jigsaw_1006, the training system
#   unimmmu_jigsaw   prompt, BLINK in the training question wording. PASSK_JIGSAW_TOOLS=none
#                    (default; image-editing checkpoints, a tool call gets
#                    "There is no tool") or DetectBlackArea,InsertImage,RearrangeTiles
#                    (tool and unified checkpoints; offline, inside the workers).
#                    VisPuzzle and BLINK read the local copies under PASSK_JIGSAW_SOURCES,
#                    Uni-MMMU reads ADAEVAL_UNIMMMU_JIGSAW_DATASET (default: the pinned
#                    revision in the local Hugging Face cache; tool_server/unimmmu_eval.py).
#   chartqa          ChartQA test (2500) for Chart 10-06 checkpoints: chart_1006, the training system prompt,
#                    the bare ChartQA question, strict scoring. PASSK_CHART_TOOLS=none (default; image-editing
#                    checkpoints) or HighlightBox,DrawShape (tool and unified checkpoints; offline, inside the
#                    workers). Reads the local copy ADAEVAL_CHARTQA_DATASET.
#   aurora_depth_test, AURORA Depth500 test (50), BLINK Relative_Depth val (124), HardBLINK 3/4/5 points (372) or
#   blink_depth,       CV-Bench 3D Depth (600) for AURORA Depth 10-13 checkpoints: aurora_depth_1013, the training
#   hardblink_depth,   system prompt, each question followed by the corpus format sentence, strict letter scoring.
#   cvbench_depth      PASSK_DEPTH_TOOLS=none (default; image-editing checkpoints) or EstimateDepth (tool and unified
#                      checkpoints; Depth Anything V1-Small inside the workers, on the CPU as the corpus was built).
#                      Local copies set in the tasks; CV-Bench reads ADAEVAL_CVBENCH_DATASET (default: the pinned
#                      revision in the local Hugging Face cache).
#   countbenchqa     CountBenchQA test (491) for Counting 10-12 checkpoints: counting_1012, the training system prompt,
#                    the question followed by "Answer with a single integer.", strict integer scoring.
#                    PASSK_COUNTING_TOOLS=none (default; image-editing checkpoints) or MarkPoints (tool and unified
#                    checkpoints; offline, inside the workers). Reads the local copy ADAEVAL_COUNTBENCHQA_DATASET.
#   fsc147           FSC-147 test, counts 10-50 (703), the same protocol and tools; local copy ADAEVAL_FSC147_DATASET.
#   hrbench_4k,      HR-Bench 4K or 8K (800 each) for 0917 checkpoints: the V* protocol (four_mode_0917, Crop only),
#   hrbench_8k       VLMEvalKit's question layout and ThinkMorph-Pro's rule-based letter matching
#                    (tool_server/hrbench_eval.py). Reads ADAEVAL_HRBENCH_4K_DATASET / ADAEVAL_HRBENCH_8K_DATASET
#                    (default: the pinned revision in the local Hugging Face cache).
#   treebench        TreeBench (405) for 0917 checkpoints: the V* protocol, VLMEvalKit's question layout and
#                    ThinkMorph-Pro's scoring (tool_server/treebench_eval.py). Reads ADAEVAL_TREEBENCH_DATASET
#                    (default: the pinned revision in the local Hugging Face cache).

set -uo pipefail

: "${PASSK_CODE_ROOT:?Set PASSK_CODE_ROOT to the code/ directory}"
: "${PASSK_PLAN:?Set PASSK_PLAN to the plan JSON (scripts/run_adaeval_vstar_pool.py)}"
: "${PASSK_LOG_DIR:?Set PASSK_LOG_DIR}"
: "${PASSK_BASE_MODEL:?Set PASSK_BASE_MODEL to the BAGEL-7B-MoT directory}"

CODE_ROOT="$(cd -- "${PASSK_CODE_ROOT}" && pwd)"
PYTHON_BIN="${PASSK_PYTHON_BIN:-/path/to/workspace/conda_envs/bagel_eval/bin/python}"
WORKERS_PER_GPU="${PASSK_WORKERS_PER_GPU:-2}"
# Device-map budget of one worker; two workers share each H100.
WORKER_MEMORY="${PASSK_WORKER_MEMORY:-36GiB}"
TEMPERATURE="${PASSK_TEMPERATURE:-1.0}"
# PASSK_GREEDY=1 decodes greedily (no --do-sample; ThinkMorph's temperature 0 for a single pass): pass@1 only, and
# the sampling-only options below (top-p/k, restarts, redraws, runaway stop) must stay empty. Empty: sampled.
GREEDY="${PASSK_GREEDY:-}"
# Empty samples the whole distribution; a value in (0, 1] samples its nucleus,
# a positive TOP_K its TOP_K most likely tokens.
TOP_P="${PASSK_TOP_P:-}"
TOP_K="${PASSK_TOP_K:-}"
# Empty keeps the task file's per-round token budget and never restarts a
# question; see run_adaeval_visual_search_sharded.py --max-new-tokens and
# --restart-after-capped-rounds.
MAX_NEW_TOKENS="${PASSK_MAX_NEW_TOKENS:-}"
RESTART_AFTER="${PASSK_RESTART_AFTER_CAPPED_ROUNDS:-}"
MAX_RESTARTS="${PASSK_MAX_QUESTION_RESTARTS:-2}"
# Empty never redraws a round; see --round-redraws, --question-redraws,
# --runaway-stop (WINDOW,COUNT,PROB) and --abandon-runaway (1: on).
ROUND_REDRAWS="${PASSK_ROUND_REDRAWS:-}"
QUESTION_REDRAWS="${PASSK_QUESTION_REDRAWS:-}"
RUNAWAY_STOP="${PASSK_RUNAWAY_STOP:-}"
ABANDON_RUNAWAY="${PASSK_ABANDON_RUNAWAY:-}"
TASK="${PASSK_TASK:-vstar}"
# Questions per model call; PASSK_BATCHED_GENERATION=1 runs them together
# (run_adaeval_visual_search_sharded.py --batched-generation), at most
# PASSK_MAX_BATCHED_IMAGES images per pass (empty: all), their text steps with
# PASSK_FAST_DECODE (lean | graphs, the same tokens; empty: plain), each round
# extending the contexts its question's last round started from with
# PASSK_CONTEXT_CACHE_GIB GiB of them kept (the VAE samples, so results differ
# from runs without it; empty: rebuilt every round). PASSK_FAST_DRAW denoises
# the images without the per-layer waits on the GPU (nosync), also with Triton
# kernels (fused) or also with CUDA graphs (graphs); the same images (empty:
# eager). PASSK_MAX_SAMPLES evaluates the first questions only (checks; empty:
# all).
BATCH_SIZE="${PASSK_BATCH_SIZE:-4}"
BATCHED_GENERATION="${PASSK_BATCHED_GENERATION:-}"
MAX_BATCHED_IMAGES="${PASSK_MAX_BATCHED_IMAGES:-}"
FAST_DECODE="${PASSK_FAST_DECODE:-}"
CONTEXT_CACHE_GIB="${PASSK_CONTEXT_CACHE_GIB:-}"
FAST_DRAW="${PASSK_FAST_DRAW:-}"
MAX_SAMPLES="${PASSK_MAX_SAMPLES:-}"
JOB_TAG="${SLURM_JOB_NAME:-vs0917-passk}-${SLURM_JOB_ID:-interactive}"
# PASSK_CONTROLLER_PORT: for several pools run one after another in one job.
CONTROLLER_PORT="${PASSK_CONTROLLER_PORT:-$(( 20000 + (${SLURM_JOB_ID:-0} % 1000) * 20 ))}"
CONTROLLER_ADDR="http://127.0.0.1:${CONTROLLER_PORT}"
POINT_PORT=$(( CONTROLLER_PORT + 1 ))
POINT_MODEL="${PASSK_POINT_MODEL:-${PASSK_BASE_MODEL}/../Molmo-7B-D-0924}"

export HF_HOME="${HF_HOME:-/path/to/workspace/mllm/hf_cache}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${CODE_ROOT}/AdaReasoner:${CODE_ROOT}/AdaReasoner/tool_server:${CODE_ROOT}/ThinkMorph:${CODE_ROOT}"
export ADAEVAL_DIAGNOSTIC_DIR="${PASSK_LOG_DIR}/${JOB_TAG}-diagnostics/node"
# Sixteen workers and their data loaders share the node's CPUs.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"
unset PYTHONHOME CUDA_VISIBLE_DEVICES_OVERRIDE TF_EVAL_SAMPLE_IDS TF_EVAL_MAX_SAMPLES

fail() {
  echo "$*" >&2
  exit 2
}
[[ -f "${PASSK_PLAN}" ]] || fail "Missing plan: ${PASSK_PLAN}"
[[ -x "${PYTHON_BIN}" ]] || fail "Missing eval python: ${PYTHON_BIN}"
[[ -d "${PASSK_BASE_MODEL}" ]] || fail "Missing base model: ${PASSK_BASE_MODEL}"
[[ "${WORKERS_PER_GPU}" =~ ^[1-9]$ ]] || fail "PASSK_WORKERS_PER_GPU must be 1-9"
[[ "${BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]] || fail "PASSK_BATCH_SIZE must be a positive integer"
[[ -z "${FAST_DECODE}" || "${FAST_DECODE}" =~ ^(lean|graphs)$ ]] \
  || fail "PASSK_FAST_DECODE must be lean, graphs or empty, got ${FAST_DECODE}"
[[ -z "${FAST_DECODE}" || -n "${BATCHED_GENERATION}" ]] || fail "PASSK_FAST_DECODE needs PASSK_BATCHED_GENERATION=1"
[[ -z "${CONTEXT_CACHE_GIB}" || "${CONTEXT_CACHE_GIB}" =~ ^[0-9]+([.][0-9]+)?$ ]] \
  || fail "PASSK_CONTEXT_CACHE_GIB must be a number of GiB or empty, got ${CONTEXT_CACHE_GIB}"
[[ -z "${CONTEXT_CACHE_GIB}" || -n "${BATCHED_GENERATION}" ]] \
  || fail "PASSK_CONTEXT_CACHE_GIB needs PASSK_BATCHED_GENERATION=1"
[[ -z "${FAST_DRAW}" || "${FAST_DRAW}" =~ ^(nosync|fused|graphs)$ ]] \
  || fail "PASSK_FAST_DRAW must be nosync, fused, graphs or empty, got ${FAST_DRAW}"
case "${TASK}" in
  vstar)
    protocol=(--tasks vstar --tool-prompt-protocol four_mode_0917 --tool-selection Crop
              --crop-coordinate-mode relative_0_1) ;;
  vsp)
    [[ -d "${POINT_MODEL}" ]] || fail "Missing Point model: ${POINT_MODEL}"
    # The Point GPU holds Molmo next to one worker only (--single-worker-gpus).
    # PASSK_WORKER_MEMORY does not guard it: a one-GPU worker stages the model
    # on the CPU and moves all of it to cuda:0, so max_memory_per_gpu is unused.
    export ADAEVAL_VSP_DATASET="${ADAEVAL_VSP_DATASET:-/path/to/workspace/mllm/data_generation/runs/frozen_lake_1001/sources/AdaReasoner__AdaEval-VSP}"
    export ADAEVAL_VSP_QUESTION_FORMAT=neutral
    [[ -d "${ADAEVAL_VSP_DATASET}" ]] || fail "Missing AdaEval-VSP copy: ${ADAEVAL_VSP_DATASET}"
    protocol=(--tasks vsp --tool-prompt-protocol frozen_lake_1001 --tool-selection Point,Draw2DPath
              --required-online-tools Point) ;;
  unimmmu_maze)
    export ADAEVAL_UNIMMMU_MAZE_DATASET="${ADAEVAL_UNIMMMU_MAZE_DATASET:-${HF_HOME}/hub/datasets--lmms-lab-eval--UniMMMU/snapshots/1bf736efa13c161522b196f1390122b8ed73bb26/maze/test-00000-of-00001.parquet}"
    [[ -f "${ADAEVAL_UNIMMMU_MAZE_DATASET}" ]] || fail "Missing Uni-MMMU Maze copy: ${ADAEVAL_UNIMMMU_MAZE_DATASET}"
    [[ -d "${POINT_MODEL}" ]] || fail "Missing Point model: ${POINT_MODEL}"
    protocol=(--tasks unimmmu_maze --tool-prompt-protocol frozen_lake_1001 --tool-selection Point,Draw2DPath
              --required-online-tools Point) ;;
  vispuzzle|jigsaw_blink|unimmmu_jigsaw)
    JIGSAW_SOURCES="${PASSK_JIGSAW_SOURCES:-/path/to/workspace/mllm/data_generation/runs/jigsaw_1001/sources}"
    export ADAEVAL_VISPUZZLE_DATASET="${ADAEVAL_VISPUZZLE_DATASET:-${JIGSAW_SOURCES}/ThinkMorph__VisPuzzle}"
    export ADAEVAL_BLINK_JIGSAW_DATASET="${ADAEVAL_BLINK_JIGSAW_DATASET:-${JIGSAW_SOURCES}/BLINK-Benchmark__BLINK}"
    export ADAEVAL_JIGSAW_QUESTION_FORMAT=neutral
    if [[ "${TASK}" == unimmmu_jigsaw ]]; then
      export ADAEVAL_UNIMMMU_JIGSAW_DATASET="${ADAEVAL_UNIMMMU_JIGSAW_DATASET:-${HF_HOME}/hub/datasets--lmms-lab-eval--UniMMMU/snapshots/1bf736efa13c161522b196f1390122b8ed73bb26/jigsaw/test-00000-of-00001.parquet}"
      [[ -f "${ADAEVAL_UNIMMMU_JIGSAW_DATASET}" ]] || fail "Missing Uni-MMMU Jigsaw copy: ${ADAEVAL_UNIMMMU_JIGSAW_DATASET}"
    else
      [[ -d "${ADAEVAL_VISPUZZLE_DATASET}" && -d "${ADAEVAL_BLINK_JIGSAW_DATASET}" ]] \
        || fail "Missing VisPuzzle or BLINK copy under ${JIGSAW_SOURCES}"
    fi
    JIGSAW_TOOLS="${PASSK_JIGSAW_TOOLS:-none}"
    [[ "${JIGSAW_TOOLS}" == none || "${JIGSAW_TOOLS}" == DetectBlackArea,InsertImage,RearrangeTiles ]] \
      || fail "PASSK_JIGSAW_TOOLS must be none or DetectBlackArea,InsertImage,RearrangeTiles, got ${JIGSAW_TOOLS}"
    protocol=(--tasks "${TASK}" --tool-prompt-protocol jigsaw_1006 --tool-selection "${JIGSAW_TOOLS}") ;;
  chartqa)
    export ADAEVAL_CHARTQA_DATASET="${ADAEVAL_CHARTQA_DATASET:-/path/to/workspace/mllm/hf_cache/datasets_raw/ChartQA/test-00000-of-00001.parquet}"
    [[ -f "${ADAEVAL_CHARTQA_DATASET}" ]] || fail "Missing ChartQA test copy: ${ADAEVAL_CHARTQA_DATASET}"
    CHART_TOOLS="${PASSK_CHART_TOOLS:-none}"
    [[ "${CHART_TOOLS}" == none || "${CHART_TOOLS}" == HighlightBox,DrawShape ]] \
      || fail "PASSK_CHART_TOOLS must be none or HighlightBox,DrawShape, got ${CHART_TOOLS}"
    protocol=(--tasks chartqa --tool-prompt-protocol chart_1006 --tool-selection "${CHART_TOOLS}") ;;
  aurora_depth_test|blink_depth|hardblink_depth|cvbench_depth)
    DEPTH_TOOLS="${PASSK_DEPTH_TOOLS:-none}"
    [[ "${DEPTH_TOOLS}" == none || "${DEPTH_TOOLS}" == EstimateDepth ]] \
      || fail "PASSK_DEPTH_TOOLS must be none or EstimateDepth, got ${DEPTH_TOOLS}"
    # The workers load Depth Anything V1-Small from the local Hugging Face cache.
    export HF_HOME="${HF_HOME:-/path/to/workspace/mllm/hf_cache}" HF_HUB_OFFLINE=1
    if [[ "${TASK}" == cvbench_depth ]]; then
      export ADAEVAL_CVBENCH_DATASET="${ADAEVAL_CVBENCH_DATASET:-${HF_HOME}/hub/datasets--nyu-visionx--CV-Bench/snapshots/bc284db50d036958861cb60cdd7b77612052ce0d/test_3d.parquet}"
      [[ -f "${ADAEVAL_CVBENCH_DATASET}" ]] || fail "Missing CV-Bench 3D copy: ${ADAEVAL_CVBENCH_DATASET}"
    fi
    protocol=(--tasks "${TASK}" --tool-prompt-protocol aurora_depth_1013 --tool-selection "${DEPTH_TOOLS}") ;;
  countbenchqa|fsc147)
    if [[ "${TASK}" == countbenchqa ]]; then
      export ADAEVAL_COUNTBENCHQA_DATASET="${ADAEVAL_COUNTBENCHQA_DATASET:-/path/to/home/.cache/huggingface/hub/datasets--vikhyatk--CountBenchQA/snapshots/76d600309e9d6147bd3713b4cd431518ac1206c8/data/test-00000-of-00001.parquet}"
      [[ -f "${ADAEVAL_COUNTBENCHQA_DATASET}" ]] || fail "Missing CountBenchQA test copy: ${ADAEVAL_COUNTBENCHQA_DATASET}"
    else
      export ADAEVAL_FSC147_DATASET="${ADAEVAL_FSC147_DATASET:-/path/to/workspace/mllm/hf_cache/hub/datasets--isentropic--FSC147/snapshots/3e420cb6537e803dd6d4516623ce82a79c0317b8}"
      [[ -f "${ADAEVAL_FSC147_DATASET}/annotation_FSC147_384.json" ]] || fail "Missing FSC-147 copy: ${ADAEVAL_FSC147_DATASET}"
    fi
    COUNTING_TOOLS="${PASSK_COUNTING_TOOLS:-none}"
    [[ "${COUNTING_TOOLS}" == none || "${COUNTING_TOOLS}" == MarkPoints ]] \
      || fail "PASSK_COUNTING_TOOLS must be none or MarkPoints, got ${COUNTING_TOOLS}"
    protocol=(--tasks "${TASK}" --tool-prompt-protocol counting_1012 --tool-selection "${COUNTING_TOOLS}") ;;
  hrbench_4k|hrbench_8k)
    HRBENCH_SPLIT="${TASK#hrbench_}"
    HRBENCH_VAR="ADAEVAL_HRBENCH_${HRBENCH_SPLIT^^}_DATASET"
    export "${HRBENCH_VAR}=${!HRBENCH_VAR:-${HF_HOME}/hub/datasets--DreamMr--HR-Bench/snapshots/83b9013d6293b85dc507e87199ca52517536939c/hr_bench_${HRBENCH_SPLIT}.parquet}"
    [[ -f "${!HRBENCH_VAR}" ]] || fail "Missing HR-Bench ${HRBENCH_SPLIT} copy: ${!HRBENCH_VAR}"
    protocol=(--tasks "${TASK}" --tool-prompt-protocol four_mode_0917 --tool-selection Crop
              --crop-coordinate-mode relative_0_1) ;;
  treebench)
    export ADAEVAL_TREEBENCH_DATASET="${ADAEVAL_TREEBENCH_DATASET:-${HF_HOME}/hub/datasets--HaochenWang--TreeBench/snapshots/a4eb437ab71d14f6ab1a4cf05213d0f72f831b71/TreeBench.tsv}"
    [[ -f "${ADAEVAL_TREEBENCH_DATASET}" ]] || fail "Missing TreeBench copy: ${ADAEVAL_TREEBENCH_DATASET}"
    protocol=(--tasks treebench --tool-prompt-protocol four_mode_0917 --tool-selection Crop
              --crop-coordinate-mode relative_0_1) ;;
  *) fail "PASSK_TASK must be vstar, vsp, unimmmu_maze, vispuzzle, jigsaw_blink, unimmmu_jigsaw, chartqa, aurora_depth_test, blink_depth, hardblink_depth, cvbench_depth, countbenchqa, fsc147, hrbench_4k, hrbench_8k or treebench, got ${TASK}" ;;
esac
mkdir -p "${PASSK_LOG_DIR}" "${ADAEVAL_DIAGNOSTIC_DIR}"
cd "${CODE_ROOT}"

# PASSK_GPUS and PASSK_WORKER_SCRIPT exist for dry runs without GPUs. A
# GPU-shared job gets only some of a node's cards; Slurm names them in
# CUDA_VISIBLE_DEVICES, and the workers must use exactly those.
if [[ -n "${PASSK_GPUS:-}" ]]; then
  GPUS="${PASSK_GPUS}"
elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != NoDevFiles ]]; then
  GPUS="${CUDA_VISIBLE_DEVICES}"
else
  gpu_count="$(nvidia-smi -L | grep -c '^GPU ')"
  (( gpu_count > 0 )) || fail "nvidia-smi reports no GPU"
  GPUS="$(seq -s, 0 $(( gpu_count - 1 )))"
fi

echo "job_id=${SLURM_JOB_ID:-unknown} node=${SLURMD_NODENAME:-$(hostname)} cpus=$(nproc)"
echo "code_snapshot=${CODE_ROOT}"
echo "plan=${PASSK_PLAN}"
echo "task=${TASK} ${protocol[*]}"
if [[ -n "${GREEDY}" ]]; then
  [[ "${GREEDY}" == 1 ]] || fail "PASSK_GREEDY must be 1 or empty, got ${GREEDY}"
  [[ -z "${TOP_P}${TOP_K}${RESTART_AFTER}${ROUND_REDRAWS}${QUESTION_REDRAWS}${RUNAWAY_STOP}${ABANDON_RUNAWAY}" ]] \
    || fail "PASSK_GREEDY=1 takes no sampling option (top-p/k, restarts, redraws, runaway stop, abandon)"
  sampling=()
  echo "decoding=greedy${MAX_NEW_TOKENS:+ max_new_tokens=${MAX_NEW_TOKENS}}"
else
  sampling=(--do-sample --temperature "${TEMPERATURE}" ${TOP_P:+--top-p "${TOP_P}"} ${TOP_K:+--top-k "${TOP_K}"})
fi
[[ -n "${GREEDY}" ]] || echo "decoding=sample temperature=${TEMPERATURE}${TOP_P:+ top_p=${TOP_P}}${TOP_K:+ top_k=${TOP_K}}${MAX_NEW_TOKENS:+ max_new_tokens=${MAX_NEW_TOKENS}}${RESTART_AFTER:+ restart_after_capped_rounds=${RESTART_AFTER} max_question_restarts=${MAX_RESTARTS}}${ROUND_REDRAWS:+ round_redraws=${ROUND_REDRAWS}}${QUESTION_REDRAWS:+ question_redraws=${QUESTION_REDRAWS}}${RUNAWAY_STOP:+ runaway_stop=${RUNAWAY_STOP}}${ABANDON_RUNAWAY:+ abandon_runaway}"
echo "gpus=${GPUS} workers_per_gpu=${WORKERS_PER_GPU} worker_memory=${WORKER_MEMORY}"
echo "batch_size=${BATCH_SIZE}${BATCHED_GENERATION:+ batched_generation}${MAX_BATCHED_IMAGES:+ max_batched_images=${MAX_BATCHED_IMAGES}}${FAST_DECODE:+ fast_decode=${FAST_DECODE}}${CONTEXT_CACHE_GIB:+ context_cache_gib=${CONTEXT_CACHE_GIB}}${FAST_DRAW:+ fast_draw=${FAST_DRAW}}${MAX_SAMPLES:+ max_samples=${MAX_SAMPLES}}"
echo "started_at=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null

PIDS=()
cleanup() {
  local status=$? pid
  trap - EXIT INT TERM
  for pid in "${PIDS[@]}"; do
    kill -TERM "${pid}" 2>/dev/null
  done
  sleep 5
  for pid in "${PIDS[@]}"; do
    kill -KILL "${pid}" 2>/dev/null
  done
  echo "finished_at=$(date --iso-8601=seconds) exit=${status}"
  exit "${status}"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

# One tool controller serves every worker. Crop and Draw2DPath run inside the
# workers; the controller answers which online tools exist (Point for vsp and unimmmu_maze only).
"${PYTHON_BIN}" -u scripts/adaeval_diagnostics.py bootstrap --label controller \
  --module tool_server.tool_workers.online_workers.controller -- \
  --host 127.0.0.1 --port "${CONTROLLER_PORT}" \
  > "${PASSK_LOG_DIR}/${JOB_TAG}-controller.log" 2>&1 &
PIDS+=("$!")
ready=false
for attempt in $(seq 1 150); do
  kill -0 "${PIDS[0]}" 2>/dev/null || break
  if "${PYTHON_BIN}" -u scripts/adaeval_diagnostics.py probe --stage controller \
      --address "${CONTROLLER_ADDR}" --attempt "${attempt}" --service-pid "${PIDS[0]}" \
      >> "${PASSK_LOG_DIR}/${JOB_TAG}-controller.log" 2>&1; then
    ready=true
    break
  fi
  sleep 2
done
[[ "${ready}" == true ]] || fail "Tool controller not ready; see ${PASSK_LOG_DIR}/${JOB_TAG}-controller.log"
echo "controller=${CONTROLLER_ADDR}"

single_worker=()
if [[ "${TASK}" == vsp || "${TASK}" == unimmmu_maze ]]; then
  # PASSK_POINT_GPU: a GPU outside PASSK_GPUS holds only Point servers (no evaluation worker).
  POINT_GPU="${PASSK_POINT_GPU:-${GPUS%%,*}}"
  # One sequential pass puts the Point weights in the page cache before they are loaded.
  prefetch_started=$(date +%s)
  cat "${POINT_MODEL}"/*.safetensors > /dev/null || fail "Could not read the Point weights in ${POINT_MODEL}"
  echo "point weights prefetched in $(( $(date +%s) - prefetch_started ))s"
  CUDA_VISIBLE_DEVICES="${POINT_GPU}" "${PYTHON_BIN}" -u scripts/adaeval_diagnostics.py bootstrap --label point \
    --module tool_server.tool_workers.online_workers.molmo_point_worker -- \
    --host 127.0.0.1 --port "${POINT_PORT}" \
    --controller_addr "${CONTROLLER_ADDR}" --worker_addr "http://127.0.0.1:${POINT_PORT}" \
    --model_name Point --model_path "${POINT_MODEL}" \
    --load_4bit false --load_8bit false --model_dtype bfloat16 --model_device_map cuda:0 \
    --max_concurrency "${PASSK_POINT_MAX_CONCURRENCY:-1}" \
    > "${PASSK_LOG_DIR}/${JOB_TAG}-point.log" 2>&1 &
  PIDS+=("$!")
  ready=false
  # Up to 30 min: the load took up to 23 min before the prefetch above.
  for attempt in $(seq 1 900); do
    kill -0 "${PIDS[1]}" 2>/dev/null || break
    if "${PYTHON_BIN}" -u scripts/adaeval_diagnostics.py probe --stage point \
        --address "${CONTROLLER_ADDR}" --attempt "${attempt}" \
        --service-pid "${PIDS[0]}" --service-pid "${PIDS[1]}" \
        >> "${PASSK_LOG_DIR}/${JOB_TAG}-point.log" 2>&1; then
      ready=true
      break
    fi
    sleep 2
  done
  [[ "${ready}" == true ]] || fail "Point backend not ready; see ${PASSK_LOG_DIR}/${JOB_TAG}-point.log"
  # 2026-10-27: one Molmo server answers about one call per 1.5 s on one CPU core while a worker waits on each of
  # its calls in turn, so FL with three or four workers queued on it. PASSK_POINT_SERVERS=N starts N-1 more on the
  # same GPU (ports POINT_PORT+1..; the controller hands them out in turn).
  for (( extra = 1; extra < ${PASSK_POINT_SERVERS:-1}; extra++ )); do
    port=$(( POINT_PORT + extra ))
    CUDA_VISIBLE_DEVICES="${POINT_GPU}" "${PYTHON_BIN}" -u scripts/adaeval_diagnostics.py bootstrap --label "point${extra}" \
      --module tool_server.tool_workers.online_workers.molmo_point_worker -- \
      --host 127.0.0.1 --port "${port}" \
      --controller_addr "${CONTROLLER_ADDR}" --worker_addr "http://127.0.0.1:${port}" \
      --model_name Point --model_path "${POINT_MODEL}" \
      --load_4bit false --load_8bit false --model_dtype bfloat16 --model_device_map cuda:0 \
      --max_concurrency "${PASSK_POINT_MAX_CONCURRENCY:-1}" \
      > "${PASSK_LOG_DIR}/${JOB_TAG}-point${extra}.log" 2>&1 &
    PIDS+=("$!")
  done
  echo "point=GPU ${POINT_GPU} ports ${POINT_PORT}..$(( POINT_PORT + ${PASSK_POINT_SERVERS:-1} - 1 ))"
  [[ ",${GPUS}," == *",${POINT_GPU},"* ]] && single_worker=(--single-worker-gpus "${POINT_GPU}")
fi

# Read every checkpoint once before the workers load it concurrently; the
# loaders then fault against page cache instead of disk. Each file is read in
# PREWARM_STREAMS parallel segments and all files at once: one stream reads
# about 160 MB/s here, twelve about 1.3 GB/s (three 29 GB checkpoints in ~70 s
# instead of ~14 min).
PREWARM_STREAMS="${PASSK_PREWARM_STREAMS:-4}"
mapfile -t weights < <("${PYTHON_BIN}" -c '
import json, sys
plan = json.load(open(sys.argv[1]))
for path in dict.fromkeys(run["checkpoint"] for run in plan["runs"]):
    print(path)
' "${PASSK_PLAN}")
weights+=("${PASSK_BASE_MODEL}/ae.safetensors")
start=${SECONDS}
prewarm_pids=()
for weight in "${weights[@]}"; do
  [[ -f "${weight}" ]] || continue
  blocks=$(( ($(stat -c %s "${weight}") + 8388607) / 8388608 ))
  per=$(( (blocks + PREWARM_STREAMS - 1) / PREWARM_STREAMS ))
  for (( part = 0; part < PREWARM_STREAMS; part++ )); do
    dd if="${weight}" of=/dev/null bs=8M skip=$(( part * per )) count="${per}" status=none 2>/dev/null &
    prewarm_pids+=($!)
  done
done
prewarm_failed=0
for pid in "${prewarm_pids[@]}"; do wait "${pid}" || prewarm_failed=$(( prewarm_failed + 1 )); done
echo "prewarmed ${#weights[@]} files in $(( SECONDS - start ))s with ${PREWARM_STREAMS} streams each" \
  "(${prewarm_failed} streams failed; continuing)"

# The extra Point servers load while the checkpoints are read above; a worker binds its server when a unit starts,
# so the pool waits (up to 10 min) for them to register before the first units go out.
if [[ "${TASK}" == vsp || "${TASK}" == unimmmu_maze ]]; then
  for (( extra = 1; extra < ${PASSK_POINT_SERVERS:-1}; extra++ )); do
    for attempt in $(seq 1 300); do
      grep -q "Send heart beat" "${PASSK_LOG_DIR}/${JOB_TAG}-point${extra}.log" 2>/dev/null && break
      sleep 2
    done
    grep -q "Send heart beat" "${PASSK_LOG_DIR}/${JOB_TAG}-point${extra}.log" 2>/dev/null \
      && echo "point${extra} ready" || echo "point${extra} not ready after 10 min; continuing"
  done
fi

"${PYTHON_BIN}" -u scripts/run_adaeval_vstar_pool.py \
  --plan "${PASSK_PLAN}" --gpus "${GPUS}" --workers-per-gpu "${WORKERS_PER_GPU}" "${single_worker[@]}" \
  --log-dir "${PASSK_LOG_DIR}" --job-tag "${JOB_TAG}" --python-bin "${PYTHON_BIN}" \
  ${PASSK_WORKER_SCRIPT:+--worker-script "${PASSK_WORKER_SCRIPT}"} \
  -- \
  --mode unified "${protocol[@]}" \
  --batch-size "${BATCH_SIZE}" --max-tool-rounds 12 \
  ${BATCHED_GENERATION:+--batched-generation} ${MAX_BATCHED_IMAGES:+--max-batched-images "${MAX_BATCHED_IMAGES}"} \
  ${FAST_DECODE:+--fast-decode "${FAST_DECODE}"} \
  ${CONTEXT_CACHE_GIB:+--context-cache-gib "${CONTEXT_CACHE_GIB}"} \
  ${FAST_DRAW:+--fast-draw "${FAST_DRAW}"} \
  ${MAX_SAMPLES:+--max-samples "${MAX_SAMPLES}"} \
  --max-memory-per-gpu "${WORKER_MEMORY}" \
  --base-model-path "${PASSK_BASE_MODEL}" \
  --controller-addr "${CONTROLLER_ADDR}" \
  ${sampling[@]+"${sampling[@]}"} \
  ${MAX_NEW_TOKENS:+--max-new-tokens "${MAX_NEW_TOKENS}"} \
  ${RESTART_AFTER:+--restart-after-capped-rounds "${RESTART_AFTER}" --max-question-restarts "${MAX_RESTARTS}"} \
  ${ROUND_REDRAWS:+--round-redraws "${ROUND_REDRAWS}"} ${QUESTION_REDRAWS:+--question-redraws "${QUESTION_REDRAWS}"} \
  ${RUNAWAY_STOP:+--runaway-stop "${RUNAWAY_STOP}"} ${ABANDON_RUNAWAY:+--abandon-runaway} &
POOL_PID=$!
PIDS+=("${POOL_PID}")
wait "${POOL_PID}"
