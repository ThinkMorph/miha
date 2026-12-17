#!/usr/bin/env bash
set -uo pipefail

usage() {
  cat >&2 <<'TXT'
usage: BASE_MODEL=DIR POLICY=DIR POINT_MODEL=DIR DATA_DIR=DIR OUTPUT_DIR=DIR TOOL_PYTHON=PATH \
         scripts/train_rl.sh [hydra overrides, for example num_rollouts=50 backend.optimizer_cfg.learning_rate=2e-5]

BASE_MODEL   BAGEL-7B-MoT folder              POLICY       SFT checkpoint folder holding model.safetensors
POINT_MODEL  Molmo-7B-D-0924 folder           DATA_DIR     output of prepare_data.py rl
OUTPUT_DIR   checkpoints and logs             TOOL_PYTHON  python of the SFT and evaluation environment
optional: PYTHON (python of the RL environment), NGPU (4), PORT (24000), CONFIG (unified_rl/miha_rl)

Every GPU runs one Point service beside training. A run continues from the newest checkpoint in OUTPUT_DIR.
TXT
  exit 2
}

for name in BASE_MODEL POLICY POINT_MODEL DATA_DIR OUTPUT_DIR TOOL_PYTHON; do
  [[ -n "${!name:-}" ]] || usage
done
NGPU="${NGPU:-4}"
PORT="${PORT:-24000}"
CONFIG="${CONFIG:-unified_rl/miha_rl}"
PYTHON="${PYTHON:-python}"
PYTHON="$(command -v "${PYTHON}")" || { echo "PYTHON not found" >&2; exit 2; }
TOOL_PYTHON="$(command -v "${TOOL_PYTHON}")" || { echo "TOOL_PYTHON not found" >&2; exit 2; }
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../code" && pwd)"
mkdir -p "${OUTPUT_DIR}/logs" "${OUTPUT_DIR}/checkpoints"
for name in BASE_MODEL POLICY POINT_MODEL DATA_DIR OUTPUT_DIR; do
  printf -v "${name}" '%s' "$(cd "${!name}" && pwd)"
  [[ -n "${!name}" ]] || exit 2
done
[[ -f "${POLICY}/model.safetensors" ]] || { echo "${POLICY} lacks model.safetensors" >&2; exit 2; }
[[ -f "${DATA_DIR}/questions.parquet" ]] || { echo "${DATA_DIR} was not written by prepare_data.py rl" >&2; exit 2; }

export BAGEL_BASE="${BASE_MODEL}" POLICY_CKPT="${POLICY}" CKPT_DIR="${OUTPUT_DIR}/checkpoints"
export THINKMORPH_ROOT="${CODE}/ThinkMorph" ADAREASONER_ROOT="${CODE}/AdaReasoner"
export RL_QUESTIONS="${DATA_DIR}/questions.parquet" RL_PROMPTS="${DATA_DIR}/prompts.jsonl" RL_VS_KEYS="${DATA_DIR}/answer_keys.json"
export ADAEVAL_ESTIMATE_DEPTH_MARKERS=1 ADAEVAL_ESTIMATE_DEPTH_DEVICE="${ADAEVAL_ESTIMATE_DEPTH_DEVICE:-cuda}"
export UNIRL_RL_METRICS="${OUTPUT_DIR}/metrics.jsonl" UNIRL_PARTIAL_LOG="${OUTPUT_DIR}/rollout_steps.jsonl"
export UNIRL_RL_GROUPS="${OUTPUT_DIR}/groups.jsonl"
export UNIRL_REPLAY_ATTENTION=segments UNIRL_SEGMENT_GQA=1 UNIRL_STOP_KEEP_TOOLS=1 UNIRL_TOOL_DEDUP=1
export UNIRL_KV_FULL_CACHE_FLOOR=0.5 UNIRL_GENERATION_TIMEOUT=6000
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export ADAEVAL_DIAGNOSTIC_DIR="${OUTPUT_DIR}/logs/diagnostics" RAY_AUTH_MODE=disabled
SCRATCH="$(mktemp -d /tmp/miha_rl.XXXXXX)"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${SCRATCH}/triton}"
TOOL_PATH="${CODE}/AdaReasoner:${CODE}/AdaReasoner/tool_server:${CODE}/ThinkMorph:${CODE}"
RL_PATH="${CODE}/AdaReasoner:${CODE}/AdaReasoner/tool_server:${CODE}/ThinkMorph:${CODE}/UniRL"
RAY="$(dirname "${PYTHON}")/ray"

SERVICES=()
RAY_STARTED=0
cleanup() {
  (( ${#SERVICES[@]} )) && kill "${SERVICES[@]}" 2>/dev/null
  (( RAY_STARTED )) && "${RAY}" stop > /dev/null 2>&1
  rm -rf "${SCRATCH}"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

OVERRIDES=("num_devices=${NGPU}" "$@")
LATEST="$(for dir in "${CKPT_DIR}"/checkpoint-*; do
  [[ -f "${dir}/trainer_state.json" && -f "${dir}/checkpoint.pt" ]] && echo "${dir##*-}"
done | sort -n | tail -1)"
[[ -n "${LATEST}" ]] && OVERRIDES+=("+load_dir=${CKPT_DIR}/checkpoint-${LATEST}")

cd "${CODE}" || exit 2
VISIBLE="${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $(( NGPU - 1 )))}"
IFS=, read -ra GPUS <<< "${VISIBLE}"
(( ${#GPUS[@]} >= NGPU )) || { echo "CUDA_VISIBLE_DEVICES lists fewer than ${NGPU} GPUs" >&2; exit 2; }
CONTROLLERS=()
for (( g = 0; g < NGPU; g++ )); do
  port=$(( PORT + 10 * g ))
  CONTROLLERS+=("http://127.0.0.1:${port}")
  PYTHONPATH="${TOOL_PATH}" "${TOOL_PYTHON}" -u -m tool_server.tool_workers.online_workers.controller \
    --host 127.0.0.1 --port "${port}" > "${OUTPUT_DIR}/logs/controller_${g}.log" 2>&1 &
  SERVICES+=("$!")
  PYTHONPATH="${TOOL_PATH}" CUDA_VISIBLE_DEVICES="${GPUS[g]}" \
    "${TOOL_PYTHON}" -u -m tool_server.tool_workers.online_workers.molmo_point_worker \
    --host 127.0.0.1 --port $(( port + 1 )) --controller_addr "${CONTROLLERS[g]}" \
    --worker_addr "http://127.0.0.1:$(( port + 1 ))" --model_name Point --model_path "${POINT_MODEL}" \
    --load_4bit true --load_8bit false --model_dtype bfloat16 --model_device_map cuda:0 --max_concurrency 1 \
    > "${OUTPUT_DIR}/logs/point_${g}.log" 2>&1 &
  SERVICES+=("$!")
done
for (( g = 0; g < NGPU; g++ )); do
  ready=0
  for attempt in $(seq 1 600); do
    kill -0 "${SERVICES[2 * g + 1]}" 2>/dev/null || break
    if PYTHONPATH="${TOOL_PATH}" "${TOOL_PYTHON}" scripts/adaeval_diagnostics.py probe --stage point \
        --address "${CONTROLLERS[g]}" --attempt "${attempt}" --service-pid "${SERVICES[2 * g]}" \
        --service-pid "${SERVICES[2 * g + 1]}" >> "${OUTPUT_DIR}/logs/probe_${g}.log" 2>&1; then
      ready=1
      break
    fi
    sleep 2
  done
  (( ready )) || { echo "Point service ${g} did not start, see ${OUTPUT_DIR}/logs/point_${g}.log" >&2; exit 1; }
done
echo "${NGPU} Point services are ready"
ADAEVAL_CONTROLLER="$(IFS=,; echo "${CONTROLLERS[*]}")"
export ADAEVAL_CONTROLLER

export PYTHONPATH="${RL_PATH}" CUDA_VISIBLE_DEVICES="${VISIBLE}"
"${RAY}" start --head --node-ip-address=127.0.0.1 --port=$(( PORT + 7 )) --num-gpus="${NGPU}" \
  --num-cpus=$(( 4 * NGPU )) --object-store-memory=$(( 16 * 1024 ** 3 )) --include-dashboard=false \
  --temp-dir="${SCRATCH}/ray" --disable-usage-stats > "${OUTPUT_DIR}/logs/ray_start.log" 2>&1 \
  || { echo "ray did not start, see ${OUTPUT_DIR}/logs/ray_start.log" >&2; exit 1; }
RAY_STARTED=1
export RAY_ADDRESS="127.0.0.1:$(( PORT + 7 ))"

cd "${CODE}/UniRL" || exit 2
"${PYTHON}" -u -m unirl.train_ar --config-name="${CONFIG}" "${OVERRIDES[@]}" \
  hydra.run.dir="${OUTPUT_DIR}/logs/hydra" 2>&1 | tee -a "${OUTPUT_DIR}/logs/train.log"
exit "${PIPESTATUS[0]}"
