#!/usr/bin/env bash
set -euo pipefail

A="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${TASK:?TASK must be fl, vs, jigsaw, depth or joint}"
: "${VARIANT:?VARIANT must be r0, half, native, r088, r040 (fl/vs/jigsaw), multi, answer_only, text_only, tool_only, image_editing (depth) or uni (joint)}"
: "${NGPU:?NGPU must be 1 or 4}"
: "${DATA_UNIFIED:?DATA_UNIFIED must be the data/unified directory}"
: "${BASE_MODEL:?BASE_MODEL must be the BAGEL-7B-MoT directory}"
: "${RUNS_ROOT:?RUNS_ROOT must be the output directory}"
: "${PYTHON_BIN:?PYTHON_BIN must be an absolute python path}"

case "${TASK}" in
  fl)     SUB=frozen_lake;       DEFAULT_STEPS=2000; VARIANTS="r0 half native r088" ;;
  vs)     SUB=visual_search;     DEFAULT_STEPS=1000; VARIANTS="r0 half native r088" ;;
  jigsaw) SUB=jigsaw/thinkmorph; DEFAULT_STEPS=1000; VARIANTS="r0 half native r040" ;;
  depth)  SUB=aurora_depth;      DEFAULT_STEPS=1000; VARIANTS="multi answer_only text_only tool_only image_editing" ;;
  joint)  SUB=.;                 DEFAULT_STEPS=2000; VARIANTS="uni" ;;
  *) echo "unknown TASK ${TASK}" >&2; exit 2 ;;
esac
[[ " ${VARIANTS} " == *" ${VARIANT} "* ]] || { echo "TASK ${TASK} takes VARIANT in: ${VARIANTS}" >&2; exit 2; }
STEPS="${STEPS:-${DEFAULT_STEPS}}"
[[ "${STEPS}" =~ ^[1-9][0-9]*$ ]] || { echo "STEPS must be a positive integer" >&2; exit 2; }

case "${NGPU}" in
  1) SHARDING=NO_SHARD;     BY_ROUND=True;  SUB_PACKS=1; DATA_RANKS=4; PREFETCH=16; TRAJ=8; FORWARD_TOKENS="${FORWARD_TOKENS:-30000}" ;;
  4) SHARDING=HYBRID_SHARD; BY_ROUND="${BY_ROUND:-False}"; SUB_PACKS=1; DATA_RANKS=1; PREFETCH=64; TRAJ=2; FORWARD_TOKENS=32768 ;;
  *) echo "NGPU must be 1 or 4" >&2; exit 2 ;;
esac

SEGMENT_ATTENTION="${SEGMENT_ATTENTION:-1}"
[[ "${SEGMENT_ATTENTION}" == 0 || "${SEGMENT_ATTENTION}" == 1 ]] || { echo "SEGMENT_ATTENTION must be 0 or 1" >&2; exit 2; }
SUFFIX=""; [[ "${SEGMENT_ATTENTION}" == 1 ]] && SUFFIX="_seg"
ONLY_MODE=""
case "${TASK}" in
  depth|joint)
    PACK_TOKENS="${PACK_TOKENS:-30000}"
    RUN_NAME="${RUN_NAME:-${TASK:0:1}1121_${VARIANT}_s${STEPS}_${NGPU}gpu${SUFFIX}}"
    case "${VARIANT}" in
      answer_only|text_only|tool_only) ONLY_MODE="${VARIANT}" ;;
      image_editing) ONLY_MODE=generation_only ;;
    esac ;;
  *) PACK_TOKENS="${PACK_TOKENS:-32768}" ;;
esac
[[ "${PACK_TOKENS}" =~ ^[1-9][0-9]*$ ]] || { echo "PACK_TOKENS must be a positive integer" >&2; exit 2; }
RUN_NAME="${RUN_NAME:-swr_${TASK}_${VARIANT}_s${STEPS}_${NGPU}gpu${SUFFIX}}"
RUN_DIR="${RUNS_ROOT}/${RUN_NAME}"
VIEW="${VIEW_ROOT:-${RUN_DIR}}/view_${TASK}_${VARIANT}"
mkdir -p "${RUN_DIR}/logs"
SAVE_AT="${SAVE_AT:-}"
[[ -z "${SAVE_AT}" || "${SAVE_AT}" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || { echo "SAVE_AT must be comma-separated steps" >&2; exit 2; }
SEED="${DATA_SEED:-42}"
compgen -G "${RUN_DIR}/checkpoints/[0-9]*/optimizer.*.pt" > /dev/null && SEED="${RESUME_DATA_SEED:-43}"

if [[ "${TASK}" == depth || "${TASK}" == joint ]]; then
  "${PYTHON_BIN}" "${A}/make_view_1121.py" materialize --spec "${A}/views_1121/${TASK}.json" \
    --data-unified "${DATA_UNIFIED}" --out "${VIEW}"
else
  "${PYTHON_BIN}" "${A}/make_view.py" --task-dir "${DATA_UNIFIED}/${SUB}" --variant "${VARIANT}" \
    --out "${VIEW}" --seed "${SELECT_SEED:-0}"
fi
cp "${VIEW}/ablation.json" "${RUN_DIR}/ablation.json"
read -r ROUTE ROWS < <("${PYTHON_BIN}" -c 'import json,sys; s=json.load(open(sys.argv[1])); print(s["route"], s["four_mode_train_rows"])' "${VIEW}/ablation.json")
echo "$(date --iso-8601=seconds) run=${RUN_NAME} task=${TASK} variant=${VARIANT} steps=${STEPS} ngpu=${NGPU} route=${ROUTE} rows=${ROWS} sharding=${SHARDING} data_ranks=${DATA_RANKS} forward_tokens=${FORWARD_TOKENS} pack_by_round=${BY_ROUND} segment_attention=${SEGMENT_ATTENTION} pack_tokens=${PACK_TOKENS} only_mode=${ONLY_MODE:-none} save_at=${SAVE_AT:-none} data_seed=${SEED} init=${INIT_FROM:-${BASE_MODEL}}"

echo True > "${RUN_DIR}/PACKED.txt"
cd "${A}"
exec env -u TRAIN_CUDA_DEVICES -u SAVE_EVERY -u KEEP_EPOCH_WEIGHTS -u MASTER_PORT -u NUM_EPOCHS -u NUM_WORKERS \
  -u TRAIN_ROOT -u INIT_CHECKPOINT -u GRADIENT_ACCUMULATION_STEPS -u TRAIN_ROWS -u VALIDATION_ROWS \
  -u FOUR_MODE_VALIDATION_ROWS -u VIT_TRANSFORM -u SKIP_OPTIMIZER_SAVE -u SHUFFLE_PACK_ONLY_MODE -u INIT_FROM -u SAVE_AT -u RESUME_DATA_SEED \
  OPTIMIZER=adamw LR_SCHEDULER="${LR_SCHEDULER:-cosine}" MIN_LR=0 PREFETCH_FACTOR="${PREFETCH}" SKIP_FINAL_OPTIMIZER_SAVE=1 \
  INIT_CHECKPOINT="${INIT_FROM:-${BASE_MODEL}}" DATA_SEED="${SEED}" SHUFFLE_PACK_FRESH_DATA_ON_RESUME=1 AUTO_RESUME=True \
  HF_HUB_OFFLINE=1 WANDB_MODE=offline \
  UNIFIED_TOOLCALL_ROOT="${A}" DATA_ROOT="$(dirname "${DATA_UNIFIED}")" ROUTE="${ROUTE}" \
  SFT_LAUNCHER=direct FINAL_EVAL_COMMAND=off \
  OUTPUT_ROOT="${RUN_DIR}" BASE_MODEL_PATH="${BASE_MODEL}" PYTHON_BIN="${PYTHON_BIN}" \
  MAX_NUM_TOKENS=16384 VAE_COND_DROPOUT=0.3 FL1001_ROOT="${VIEW}" FOUR_MODE_TRAIN_ROWS="${ROWS}" \
  PACK_MAX_TOKENS="${FORWARD_TOKENS}" CE_NORMALIZATION=token TOTAL_STEPS="${STEPS}" KEEP_EPOCH_WEIGHTS=False \
  VALIDATION_STEPS=0 PACK_TRAJECTORIES=True SAVE_STEPS="${SAVE_AT:+${SAVE_AT},}${STEPS}" \
  FOUR_MODE_SAMPLER=shuffle_pack SHUFFLE_PACK_TOKENS="${PACK_TOKENS}" ${ONLY_MODE:+SHUFFLE_PACK_ONLY_MODE=${ONLY_MODE}} SHUFFLE_PACK_SUB_PACKS="${SUB_PACKS}" SHUFFLE_PACK_DATA_RANKS="${DATA_RANKS}" SHUFFLE_PACK_ACCUMULATION="${SHUFFLE_PACK_ACCUMULATION:-1}" \
  SFT_NUM_GPUS="${NGPU}" TRAJECTORIES_PER_DEVICE_STEP="${TRAJ}" \
  SHARDING_STRATEGY="${SHARDING}" PACK_BY_ROUND="${BY_ROUND}" SEGMENT_ATTENTION="${SEGMENT_ATTENTION}" \
  WANDB_NAME="${RUN_NAME}" SLURM_JOB_ID="${SLURM_JOB_ID:-local-$(date +%s)}" PYTHONDONTWRITEBYTECODE=1 \
  bash "${A}/ThinkMorph/scripts/run_route_sft.sh"
