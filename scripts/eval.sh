#!/usr/bin/env bash
set -uo pipefail

usage() {
  cat >&2 <<'TXT'
usage: BASE_MODEL=DIR CHECKPOINT=FILE OUTPUT_DIR=DIR scripts/eval.sh [benchmark ...] [-- evaluator options]

benchmarks: vsp vstar hardblink vispuzzle blink_j (default: all five)

BASE_MODEL   BAGEL-7B-MoT folder
CHECKPOINT   model.safetensors of the SFT model
LORA         checkpoint.pt of an RL run, applied on top of CHECKPOINT (optional)
POINT_MODEL  Molmo-7B-D-0924 folder (vsp)
HARDBLINK    HardBLINK folder with questions/, answers/ and images/ (hardblink)
optional: GPUS (0,1,2,3), BATCH_SIZE (32), SEED (20260924), PORT (24200), PYTHON

evaluator options are passed on, for example: -- --max-samples 8
                                              -- --retry-routes tool_only,image_editing
TXT
  exit 2
}

[[ -n "${BASE_MODEL:-}" && -n "${CHECKPOINT:-}" && -n "${OUTPUT_DIR:-}" ]] || usage
BENCHMARKS=()
while [[ $# -gt 0 && "$1" != -- ]]; do
  [[ "$1" =~ ^(vsp|vstar|hardblink|vispuzzle|blink_j)$ ]] || usage
  BENCHMARKS+=("$1")
  shift
done
[[ "${1:-}" == -- ]] && shift
(( ${#BENCHMARKS[@]} )) || BENCHMARKS=(vsp vstar hardblink vispuzzle blink_j)
for benchmark in "${BENCHMARKS[@]}"; do
  [[ "${benchmark}" != vsp || -n "${POINT_MODEL:-}" ]] || { echo "vsp needs POINT_MODEL" >&2; exit 2; }
  [[ "${benchmark}" != hardblink || -d "${HARDBLINK:-}/questions" ]] || { echo "hardblink needs HARDBLINK" >&2; exit 2; }
done
[[ -f "${CHECKPOINT}" ]] || { echo "${CHECKPOINT} does not exist" >&2; exit 2; }

GPUS="${GPUS:-0,1,2,3}"
BATCH_SIZE="${BATCH_SIZE:-32}"
PORT="${PORT:-24200}"
PYTHON="${PYTHON:-python}"
PYTHON="$(command -v "${PYTHON}")" || { echo "PYTHON not found" >&2; exit 2; }
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../code" && pwd)"
mkdir -p "${OUTPUT_DIR}/logs"
OUTPUT_DIR="$(cd "${OUTPUT_DIR}" && pwd)"
BASE_MODEL="$(cd "${BASE_MODEL}" && pwd)"
CHECKPOINT="$(realpath "${CHECKPOINT}")"
[[ -n "${POINT_MODEL:-}" ]] && POINT_MODEL="$(cd "${POINT_MODEL}" && pwd)"
[[ -n "${HARDBLINK:-}" ]] && export ADAEVAL_HARDBLINK_DATASET="$(cd "${HARDBLINK}" && pwd)"
if [[ -n "${LORA:-}" ]]; then
  [[ -f "${LORA}" ]] || { echo "${LORA} does not exist" >&2; exit 2; }
  export ADAEVAL_LORA_CHECKPOINT="$(realpath "${LORA}")"
fi
export ADAEVAL_VSP_SPLITS=navigation_test ADAEVAL_VSP_QUESTION_FORMAT=neutral ADAEVAL_JIGSAW_QUESTION_FORMAT=neutral
export ADAEVAL_ESTIMATE_DEPTH_MARKERS=1 ADAEVAL_DIAGNOSTIC_DIR="${OUTPUT_DIR}/logs/diagnostics"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
CONTROLLER="http://127.0.0.1:${PORT}"
IFS=, read -ra GPU_LIST <<< "${GPUS}"

SERVICES=()
stop_point() {
  if (( ${#SERVICES[@]} )); then
    kill "${SERVICES[@]}" 2>/dev/null
    wait "${SERVICES[@]}" 2>/dev/null
  fi
  SERVICES=()
}
trap stop_point EXIT
trap 'exit 130' INT TERM

start_point() {
  local path="${CODE}/AdaReasoner:${CODE}/AdaReasoner/tool_server:${CODE}/ThinkMorph:${CODE}" attempt
  PYTHONPATH="${path}" "${PYTHON}" -u -m tool_server.tool_workers.online_workers.controller \
    --host 127.0.0.1 --port "${PORT}" > "${OUTPUT_DIR}/logs/controller.log" 2>&1 &
  SERVICES+=("$!")
  PYTHONPATH="${path}" CUDA_VISIBLE_DEVICES="${GPU_LIST[-1]}" \
    "${PYTHON}" -u -m tool_server.tool_workers.online_workers.molmo_point_worker \
    --host 127.0.0.1 --port $(( PORT + 1 )) --controller_addr "${CONTROLLER}" \
    --worker_addr "http://127.0.0.1:$(( PORT + 1 ))" --model_name Point --model_path "${POINT_MODEL}" \
    --load_4bit false --load_8bit false --model_dtype bfloat16 --model_device_map cuda:0 --max_concurrency 2 \
    > "${OUTPUT_DIR}/logs/point.log" 2>&1 &
  SERVICES+=("$!")
  for attempt in $(seq 1 600); do
    kill -0 "${SERVICES[1]}" 2>/dev/null || break
    PYTHONPATH="${path}" "${PYTHON}" scripts/adaeval_diagnostics.py probe --stage point --address "${CONTROLLER}" \
      --attempt "${attempt}" --service-pid "${SERVICES[0]}" --service-pid "${SERVICES[1]}" \
      >> "${OUTPUT_DIR}/logs/probe.log" 2>&1 && return 0
    sleep 2
  done
  echo "the Point service did not start, see ${OUTPUT_DIR}/logs/point.log" >&2
  return 1
}

report() {
  "${PYTHON}" - "${OUTPUT_DIR}/$1/metrics.jsonl" "$1" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    metrics = json.loads(handle.readline())
rows = metrics["compare_logs"]
failed = sum("GENERATION_ERROR" in str(row) for row in rows)
navigation = metrics.get("navigation_thinkmorph_rule")
accuracy = navigation["overall"]["accuracy"] if navigation else metrics["overall_accuracy"]
print(f"{sys.argv[2]}: accuracy {100 * accuracy:.2f} on {len(rows)} questions, {failed} without an answer because of errors")
sys.exit(failed == len(rows))
PY
}

cd "${CODE}" || exit 2
FAILED=()
for benchmark in "${BENCHMARKS[@]}"; do
  VIT=224,224,14
  VAE=384,192,16
  case "${benchmark}" in
    vsp)
      TASK=vsp
      OPTIONS=(--tool-prompt-protocol frozen_lake_1001 --tool-selection Point,Draw2DPath
               --controller-addr "${CONTROLLER}" --required-online-tools Point)
      start_point || { stop_point; FAILED+=("${benchmark}"); continue; }
      ;;
    vstar)
      TASK=vstar
      VIT=980,224,14
      VAE=1024,512,16
      OPTIONS=(--tool-prompt-protocol four_mode_0917 --tool-selection Crop --crop-coordinate-mode relative_0_1)
      ;;
    hardblink)
      TASK=hardblink_depth
      OPTIONS=(--tool-prompt-protocol aurora_depth_1013 --tool-selection EstimateDepth)
      ;;
    vispuzzle | blink_j)
      TASK=vispuzzle
      [[ "${benchmark}" == blink_j ]] && TASK=jigsaw_blink
      OPTIONS=(--tool-prompt-protocol jigsaw_1006 --tool-selection DetectBlackArea,InsertImage,RearrangeTiles)
      ;;
  esac
  echo "evaluating ${benchmark}"
  ADAEVAL_VIT_TRANSFORM="${VIT}" ADAEVAL_VAE_TRANSFORM="${VAE}" \
    "${PYTHON}" -u scripts/run_adaeval_visual_search_sharded.py --mode unified --tasks "${TASK}" \
    --cuda-devices "${GPUS}" --num-shards "${#GPU_LIST[@]}" --output-root "${OUTPUT_DIR}/${benchmark}" \
    --base-model-path "${BASE_MODEL}" --checkpoint "${CHECKPOINT}" \
    --batch-size "${BATCH_SIZE}" --batched-generation --max-batched-images 8 \
    --do-sample --temperature 1.0 --sampling-seed "${SEED:-20260924}" --max-new-tokens 2048 \
    --round-redraws 3 --question-redraws 6 --runaway-stop 32,12,0.01 --abandon-runaway --max-tool-rounds 12 \
    "${OPTIONS[@]}" "$@" 2>&1 | tee "${OUTPUT_DIR}/logs/${benchmark}.log"
  (( PIPESTATUS[0] == 0 )) && report "${benchmark}" || FAILED+=("${benchmark}")
  stop_point
done
(( ${#FAILED[@]} == 0 )) || { echo "failed: ${FAILED[*]}" >&2; exit 1; }
echo "results: ${OUTPUT_DIR}/<benchmark>/summary.json"
