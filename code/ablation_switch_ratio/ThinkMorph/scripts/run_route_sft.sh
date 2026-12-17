#!/usr/bin/env bash

# Route-specific SFT on the 0917 views, including the four_mode_switch mixture.
# Needs UNIFIED_TOOLCALL_ROOT (the code/ directory) and ROUTE. TRAIN_CUDA_DEVICES
# pins the run to four of a machine's GPUs.

set -euo pipefail

: "${UNIFIED_TOOLCALL_ROOT:?Set UNIFIED_TOOLCALL_ROOT to the code/ directory}"
: "${ROUTE:?Set ROUTE (direct|tool|text|generation|four_mode_switch|four_mode_without_switch|fl1001_tool|fl1001_answer|fl1001_text|fl1001_generation|fl1001_four_mode_switch|fl1001_four_mode_without_switch)}"

PROJECT_ROOT="$(cd "${UNIFIED_TOOLCALL_ROOT}" && pwd)"
# The corpus is stored physically at code/data/ (raw/ and unified/); DATA_ROOT
# overrides that.
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-/path/to/workspace/models/BAGEL-7B-MoT}"
PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/conda_envs/bagel/bin/python}"

# The published view directories were renamed to answer_only/ and tool_only/ on
# 2026-09-20 with the answer-only naming convention.  Shard basenames, parquet_info filenames, DATASET_INFO keys and the
# YAML config names still carry the literal `direct`/`tool`, so ROUTE stays the
# short route name and VIEW_DIR carries the on-disk directory.
case "${ROUTE}" in
  direct|answer_only) ROUTE=direct; VIEW_DIR=answer_only; DEFAULT_MASTER_PORT=29643 ;;
  tool|tool_only)     ROUTE=tool;   VIEW_DIR=tool_only;   DEFAULT_MASTER_PORT=29644 ;;
  # Text-only's index moved to parquet_info/text_{split}.json on 2026-09-22
  #, so the path
  # pattern below serves it unchanged.
  text|text_only)     ROUTE=text;   VIEW_DIR=text_only;   DEFAULT_MASTER_PORT=29645 ;;
  generation|generation_only)
                      ROUTE=generation; VIEW_DIR=generation_only; DEFAULT_MASTER_PORT=29646 ;;
  four_mode_switch)   VIEW_DIR=four_mode_switch; DEFAULT_MASTER_PORT=29647 ;;
  four_mode_without_switch)
                      VIEW_DIR=four_mode_without_switch; DEFAULT_MASTER_PORT=29648 ;;
  # Frozen Lake 10-01 views; their parquet_info files sit in the dataset's own
  # parquet_info/ and are named after the view.
  fl1001_tool)        VIEW_DIR=tool_only;        DEFAULT_MASTER_PORT=29649 ;;
  fl1001_generation)  VIEW_DIR=generation_only;  DEFAULT_MASTER_PORT=29650 ;;
  fl1001_answer)      VIEW_DIR=answer_only;      DEFAULT_MASTER_PORT=29653 ;;
  fl1001_text)        VIEW_DIR=text_only;        DEFAULT_MASTER_PORT=29654 ;;
  fl1001_four_mode_switch)
                      VIEW_DIR=four_mode_switch; DEFAULT_MASTER_PORT=29651 ;;
  # The same four route pools without a switch pool (FL1001_ROOT/four_mode_without_switch,
  # e.g. aurora_depth500_sft_1013); it reads the fl1001_four_mode_switch dataset names.
  fl1001_four_mode_without_switch)
                      VIEW_DIR=four_mode_without_switch; DEFAULT_MASTER_PORT=29652 ;;
  *)
    echo "Unknown ROUTE '${ROUTE}'; expected direct, tool, text, generation, four_mode_switch, four_mode_without_switch, fl1001_tool, fl1001_answer, fl1001_text, fl1001_generation, fl1001_four_mode_switch or fl1001_four_mode_without_switch" >&2
    exit 2
    ;;
esac

DATASET_ROOT="${DATASET_ROOT:-${DATA_ROOT}/unified/visual_search}"
FL1001_ROOT="${FL1001_ROOT:-${DATA_ROOT}/unified/frozen_lake}"
# A task folder (data/unified/<task> since 2026-11-04) holds every pool as <stem>/<split>/part-NNNNN.parquet beside one
# parquet_info.json (dataset_base.py matches the entries by path). FL1001_ROOT serves ROUTE=fl1001_*, DATASET_ROOT the
# Visual Search routes. Other roots keep the old layout (<pool>/<split>/, parquet_info/, four_mode_switch/ links).
FL1001_FLAT=0
[[ "${ROUTE}" == fl1001_* && -f "${FL1001_ROOT}/parquet_info.json" ]] && FL1001_FLAT=1
VS_FLAT=0
[[ "${ROUTE}" != fl1001_* && -f "${DATASET_ROOT}/parquet_info.json" ]] && VS_FLAT=1
fl_stem() { case "$1" in generation_only) echo image_editing ;; tool_generation_switch) echo tool_imageediting_switch ;; *) echo "$1" ;; esac; }
if [[ "${FL1001_FLAT}" == 1 ]]; then
  TRAIN_ROOT="${FL1001_ROOT}"
  TRAIN_INFO="${FL1001_ROOT}/parquet_info.json"
  VALIDATION_INFO="${FL1001_ROOT}/parquet_info.json"
elif [[ "${VS_FLAT}" == 1 ]]; then
  TRAIN_ROOT="${DATASET_ROOT}"
  TRAIN_INFO="${DATASET_ROOT}/parquet_info.json"
  VALIDATION_INFO="${DATASET_ROOT}/parquet_info.json"
elif [[ "${ROUTE}" == fl1001_* ]]; then
  TRAIN_ROOT="${TRAIN_ROOT:-${FL1001_ROOT}/${VIEW_DIR}}"
  TRAIN_INFO="${FL1001_ROOT}/parquet_info/${VIEW_DIR}_train.json"
  VALIDATION_INFO="${FL1001_ROOT}/parquet_info/${VIEW_DIR}_validation.json"
else
  TRAIN_ROOT="${TRAIN_ROOT:-${DATASET_ROOT}/${VIEW_DIR}}"
  TRAIN_INFO="${TRAIN_ROOT}/parquet_info/${ROUTE}_train.json"
  VALIDATION_INFO="${TRAIN_ROOT}/parquet_info/${ROUTE}_validation.json"
fi

OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/runs/visual_search_0917_${ROUTE}_sft}"

required_paths=("${BASE_MODEL_PATH}" "${BASE_MODEL_PATH}/ema.safetensors" "${PYTHON_BIN}")
FOUR_MODE_POOLS=(answer_only text_only tool_only generation_only)
if [[ "${ROUTE}" == four_mode_switch || "${ROUTE}" == fl1001_four_mode_switch ]]; then
  FOUR_MODE_POOLS+=(tool_generation_switch)
fi
if [[ "${FL1001_FLAT}" == 1 || "${VS_FLAT}" == 1 ]]; then
  flat_pools=("${VIEW_DIR}")
  [[ "${ROUTE}" == fl1001_four_mode_* || "${ROUTE}" == four_mode_* ]] && flat_pools=("${FOUR_MODE_POOLS[@]}")
  required_paths+=("${TRAIN_ROOT}/parquet_info.json")
  for mode in "${flat_pools[@]}"; do
    required_paths+=("${TRAIN_ROOT}/$(fl_stem "${mode}")/train")
  done
elif [[ "${ROUTE}" == four_mode_* || "${ROUTE}" == fl1001_four_mode_* ]]; then
  # four_mode_switch/ holds symlinks into the five views plus row-level parquet_info; four_mode_without_switch/
  # the same without the switch view (--without-switch).
  for mode in "${FOUR_MODE_POOLS[@]}"; do
    for split in train validation; do
      required_paths+=("${TRAIN_ROOT}/${split}/${mode}"
                       "${TRAIN_ROOT}/parquet_info/${mode}_${split}.json")
    done
  done
  if [[ -n "$(find -L "${TRAIN_ROOT}" -type l 2>/dev/null)" ]]; then
    echo "Broken symlinks under ${TRAIN_ROOT}; rebuild ${VIEW_DIR}" >&2
    exit 2
  fi
else
  required_paths+=("${TRAIN_ROOT}/train" "${TRAIN_ROOT}/validation" "${TRAIN_INFO}" "${VALIDATION_INFO}")
fi
for required_path in "${required_paths[@]}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Missing required path: ${required_path}" >&2
    exit 2
  fi
done

# On a whole node Slurm exposes all eight GPUs; the run takes only these.
if [[ -n "${TRAIN_CUDA_DEVICES:-}" ]]; then
  if [[ ! "${TRAIN_CUDA_DEVICES}" =~ ^[0-9]+(,[0-9]+){3}$ ]]; then
    echo "TRAIN_CUDA_DEVICES must list four GPU indices, got '${TRAIN_CUDA_DEVICES}'" >&2
    exit 2
  fi
  export CUDA_VISIBLE_DEVICES="${TRAIN_CUDA_DEVICES}"
fi

mkdir -p "${OUTPUT_ROOT}/logs" "${OUTPUT_ROOT}/checkpoints"
cd "${PROJECT_ROOT}"

echo "job_id=${SLURM_JOB_ID:-none}"
echo "node=${SLURMD_NODENAME:-unknown}"
echo "route=${ROUTE}"
echo "view_dir=${VIEW_DIR}"
echo "project_root=${PROJECT_ROOT}"
echo "base_model=${BASE_MODEL_PATH}"
echo "dataset_root=${TRAIN_ROOT}"
echo "output_root=${OUTPUT_ROOT}"
echo "python_bin=${PYTHON_BIN}"
echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "started_at=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

export ROUTE BASE_MODEL_PATH OUTPUT_ROOT PYTHON_BIN
# Every route's variables are exported every run; the dataset config names only
# the active one.  A TRAIN_ROOT override therefore has to win for that route.
# They must be absolute: dataset_info.py's defaults are relative to code/, and
# the training script runs from code/ThinkMorph/.
ANSWER_ONLY_ROOT="${DATASET_ROOT}/answer_only"
TOOL_ONLY_ROOT="${DATASET_ROOT}/tool_only"
TEXT_ONLY_ROOT="${DATASET_ROOT}/text_only"
GENERATION_ONLY_ROOT="${DATASET_ROOT}/generation_only"
case "${ROUTE}" in
  direct)     ANSWER_ONLY_ROOT="${TRAIN_ROOT}" ;;
  tool)       TOOL_ONLY_ROOT="${TRAIN_ROOT}" ;;
  text)       TEXT_ONLY_ROOT="${TRAIN_ROOT}" ;;
  generation) GENERATION_ONLY_ROOT="${TRAIN_ROOT}" ;;
esac
export VISUAL_SEARCH_0917_DIRECT_TRAIN_DIR="${ANSWER_ONLY_ROOT}/train"
export VISUAL_SEARCH_0917_DIRECT_TRAIN_PARQUET_INFO="${ANSWER_ONLY_ROOT}/parquet_info/direct_train.json"
export VISUAL_SEARCH_0917_DIRECT_VALIDATION_DIR="${ANSWER_ONLY_ROOT}/validation"
export VISUAL_SEARCH_0917_DIRECT_VALIDATION_PARQUET_INFO="${ANSWER_ONLY_ROOT}/parquet_info/direct_validation.json"
export VISUAL_SEARCH_0917_TOOL_TRAIN_DIR="${TOOL_ONLY_ROOT}/train"
export VISUAL_SEARCH_0917_TOOL_TRAIN_PARQUET_INFO="${TOOL_ONLY_ROOT}/parquet_info/tool_train.json"
export VISUAL_SEARCH_0917_TOOL_VALIDATION_DIR="${TOOL_ONLY_ROOT}/validation"
export VISUAL_SEARCH_0917_TOOL_VALIDATION_PARQUET_INFO="${TOOL_ONLY_ROOT}/parquet_info/tool_validation.json"
export VISUAL_SEARCH_0917_TEXT_TRAIN_DIR="${TEXT_ONLY_ROOT}/train"
export VISUAL_SEARCH_0917_TEXT_TRAIN_PARQUET_INFO="${TEXT_ONLY_ROOT}/parquet_info/text_train.json"
export VISUAL_SEARCH_0917_TEXT_VALIDATION_DIR="${TEXT_ONLY_ROOT}/validation"
export VISUAL_SEARCH_0917_TEXT_VALIDATION_PARQUET_INFO="${TEXT_ONLY_ROOT}/parquet_info/text_validation.json"
export VISUAL_SEARCH_0917_GENERATION_TRAIN_DIR="${GENERATION_ONLY_ROOT}/train"
export VISUAL_SEARCH_0917_GENERATION_TRAIN_PARQUET_INFO="${GENERATION_ONLY_ROOT}/parquet_info/generation_train.json"
export VISUAL_SEARCH_0917_GENERATION_VALIDATION_DIR="${GENERATION_ONLY_ROOT}/validation"
export VISUAL_SEARCH_0917_GENERATION_VALIDATION_PARQUET_INFO="${GENERATION_ONLY_ROOT}/parquet_info/generation_validation.json"
for view in four_mode_switch four_mode_without_switch; do
  FOUR_MODE_ROOT="${DATASET_ROOT}/${view}"
  if [[ "${ROUTE}" == "${view}" ]]; then
    FOUR_MODE_ROOT="${TRAIN_ROOT}"
  fi
  for mode in answer_only text_only tool_only generation_only tool_generation_switch; do
    [[ "${view}" == four_mode_without_switch && "${mode}" == tool_generation_switch ]] && continue
    for split in train validation; do
      prefix="VISUAL_SEARCH_0917_${view^^}_${mode^^}_${split^^}"
      export "${prefix}_DIR=${FOUR_MODE_ROOT}/${split}/${mode}"
      export "${prefix}_PARQUET_INFO=${FOUR_MODE_ROOT}/parquet_info/${mode}_${split}.json"
    done
  done
done
if [[ "${VS_FLAT}" == 1 ]]; then
  for pair in DIRECT:answer_only TOOL:tool_only TEXT:text_only GENERATION:generation_only; do
    for split in train validation; do
      prefix="VISUAL_SEARCH_0917_${pair%%:*}_${split^^}"
      export "${prefix}_DIR=${DATASET_ROOT}/$(fl_stem "${pair##*:}")/${split}"
      export "${prefix}_PARQUET_INFO=${DATASET_ROOT}/parquet_info.json"
    done
  done
  for view in four_mode_switch four_mode_without_switch; do
    for mode in answer_only text_only tool_only generation_only tool_generation_switch; do
      for split in train validation; do
        prefix="VISUAL_SEARCH_0917_${view^^}_${mode^^}_${split^^}"
        export "${prefix}_DIR=${DATASET_ROOT}/$(fl_stem "${mode}")/${split}"
        export "${prefix}_PARQUET_INFO=${DATASET_ROOT}/parquet_info.json"
      done
    done
  done
fi
# Frozen Lake 10-01 (dataset_info.py keys frozen_lake_1001_*), absolute for the
# same reason.
for mode in answer_only text_only tool_only generation_only; do
  FL_ROOT="${FL1001_ROOT}/${mode}"
  [[ "${ROUTE}" == fl1001_* && "${VIEW_DIR}" == "${mode}" ]] && FL_ROOT="${TRAIN_ROOT}"
  for split in train validation; do
    prefix="FROZEN_LAKE_1001_${mode^^}_${split^^}"
    if [[ "${FL1001_FLAT}" == 1 ]]; then
      export "${prefix}_DIR=${FL1001_ROOT}/$(fl_stem "${mode}")/${split}"
      export "${prefix}_PARQUET_INFO=${FL1001_ROOT}/parquet_info.json"
      continue
    fi
    export "${prefix}_DIR=${FL_ROOT}/${split}"
    export "${prefix}_PARQUET_INFO=${FL1001_ROOT}/parquet_info/${mode}_${split}.json"
  done
done
FL_FOUR_MODE_ROOT="${FL1001_ROOT}/four_mode_switch"
[[ "${ROUTE}" == fl1001_four_mode_switch || "${ROUTE}" == fl1001_four_mode_without_switch ]] && FL_FOUR_MODE_ROOT="${TRAIN_ROOT}"
for mode in answer_only text_only tool_only generation_only tool_generation_switch; do
  for split in train validation; do
    prefix="FROZEN_LAKE_1001_FOUR_MODE_SWITCH_${mode^^}_${split^^}"
    if [[ "${FL1001_FLAT}" == 1 ]]; then
      export "${prefix}_DIR=${FL1001_ROOT}/$(fl_stem "${mode}")/${split}"
      export "${prefix}_PARQUET_INFO=${FL1001_ROOT}/parquet_info.json"
      continue
    fi
    export "${prefix}_DIR=${FL_FOUR_MODE_ROOT}/${split}/${mode}"
    export "${prefix}_PARQUET_INFO=${FL_FOUR_MODE_ROOT}/parquet_info/${mode}_${split}.json"
  done
done
# A task folder has no validation split (user 2026-11-04: every row is training data). The row counts come from its
# parquet_info.json unless the caller passes them.
if [[ "${FL1001_FLAT}" == 1 || "${VS_FLAT}" == 1 ]]; then
  if [[ "${VALIDATION_STEPS:-0}" != 0 ]]; then
    echo "${TRAIN_ROOT} has no validation data; VALIDATION_STEPS must be 0, got ${VALIDATION_STEPS}" >&2
    exit 2
  fi
  export VALIDATION_STEPS=0 VALIDATION_ROWS=0
  POOL_ROWS="$("${PYTHON_BIN}" - "${TRAIN_ROOT}/parquet_info.json" <<'PY'
import json, sys
info = json.load(open(sys.argv[1]))
pools = ("answer_only", "text_only", "tool_only", "image_editing", "tool_imageediting_switch")
print(",".join(str(sum(v["num_rows"] for k, v in info.items() if k.startswith(f"{pool}/train/"))) for pool in pools))
PY
)"
  case "${ROUTE}" in
    *four_mode_without_switch)
      export FOUR_MODE_TRAIN_ROWS="${FOUR_MODE_TRAIN_ROWS:-${POOL_ROWS%,*},0}"
      export FOUR_MODE_VALIDATION_ROWS="${FOUR_MODE_VALIDATION_ROWS:-1,1,1,1,0}" ;;
    *four_mode_switch)
      export FOUR_MODE_TRAIN_ROWS="${FOUR_MODE_TRAIN_ROWS:-${POOL_ROWS}}"
      export FOUR_MODE_VALIDATION_ROWS="${FOUR_MODE_VALIDATION_ROWS:-1,1,1,1,1}" ;;
    *)
      case "${VIEW_DIR}" in
        answer_only) index=1 ;; text_only) index=2 ;; tool_only) index=3 ;; generation_only) index=4 ;;
        *) echo "No row count for view ${VIEW_DIR}" >&2; exit 2 ;;
      esac
      export TRAIN_ROWS="${TRAIN_ROWS:-$(cut -d, -f"${index}" <<< "${POOL_ROWS}")}" ;;
  esac
  echo "task_folder=${TRAIN_ROOT} pool_rows=${POOL_ROWS} (answer,text,tool,image_editing,switch)"
fi
# ranks; the trainer script still requires 8 trajectories per device-step across all GPUs (2 x 4 x 2 accumulation).
export NUM_GPUS="${SFT_NUM_GPUS:-4}"
export NPROC_PER_NODE="${NUM_GPUS}"
export NUM_SHARD="${NUM_GPUS}"
# User 2026-11-02: two set-ups only. The default is 4 trajectories per rank in one packed forward, no accumulation
# (TRAJECTORIES_PER_DEVICE_STEP=4 GRADIENT_ACCUMULATION_STEPS=1, PACK_TRAJECTORIES=True in the trainer script;
# 16 per step). The other is FOUR_MODE_SAMPLER=shuffle_pack (2026-10-31: every rank fills one pack of up to 32k per
# accumulation round; SHUFFLE_PACK_ACCUMULATION=1 by default), which keeps its 10-31 geometry.
if [[ "${FOUR_MODE_SAMPLER:-stratified}" == shuffle_pack ]]; then
  export TRAJECTORIES_PER_DEVICE_STEP="${TRAJECTORIES_PER_DEVICE_STEP:-2}"
  export GRADIENT_ACCUMULATION_STEPS="${SHUFFLE_PACK_ACCUMULATION:-1}"
else
  export TRAJECTORIES_PER_DEVICE_STEP="${TRAJECTORIES_PER_DEVICE_STEP:-4}"
  export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
fi
export MASTER_PORT="${MASTER_PORT:-${DEFAULT_MASTER_PORT}}"
export NUM_EPOCHS="${NUM_EPOCHS:-3}"
export SAVE_AT_END="${SAVE_AT_END:-True}"
export LOG_EVERY="${LOG_EVERY:-10}"
export NUM_WORKERS="${NUM_WORKERS:-1}"
export AUTO_RESUME="${AUTO_RESUME:-True}"
export ENABLE_EMA="${ENABLE_EMA:-False}"
export CHECKPOINT_MODEL_DTYPE="${CHECKPOINT_MODEL_DTYPE:-bfloat16}"
export CE_LOSS_REWEIGHTING="${CE_LOSS_REWEIGHTING:-False}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
# TOTAL_STEPS / SAVE_EVERY / VALIDATION_STEPS are derived per route by the
# training script; export them only to override (e.g. a smoke run).
for override in TOTAL_STEPS SAVE_EVERY VALIDATION_STEPS; do
  if [[ -n "${!override:-}" ]]; then
    export "${override}"
    echo "override ${override}=${!override}"
  fi
done

# SFT_LAUNCHER=srun starts the training script as a Slurm step; direct (default) runs it in this shell.
case "${SFT_LAUNCHER:-direct}" in
  srun)
    srun --nodes=1 --ntasks=1 --kill-on-bad-exit=1 \
      bash ThinkMorph/scripts/train_visual_search_0917_sft.sh
    ;;
  direct)
    bash ThinkMorph/scripts/train_visual_search_0917_sft.sh
    ;;
  *) echo "SFT_LAUNCHER must be srun or direct, got '${SFT_LAUNCHER}'" >&2; exit 2 ;;
esac

echo "finished_at=$(date --iso-8601=seconds)"
