#!/usr/bin/env bash
# Route-specific SFT on the 0917 Visual Search views, starting from BAGEL-7B-MoT.
#
# ROUTE selects direct | tool | text | generation | four_mode_switch |
# four_mode_without_switch.
# four_mode_switch mixes the four route views and the Tool/Generation switch
# view with per-step quotas proportional to their
# accepted rows, so each epoch uses every row about once; CE is shared.
# four_mode_without_switch is the same mixture without the switch pool.
# fl1001_tool, fl1001_generation and fl1001_four_mode_switch are the same three
# recipes on the Frozen Lake 10-01 views (data/unified/frozen_lake/frozen_lake_sft_1001).
# Everything that is not route-specific
# is copied from the reference run
# runs/experiments_on_minio3_and_thinkmorph_data/tool_gen_visual_search_sft_v1,
# whose training arguments are recorded verbatim in its logs/log.txt:
#   visual_gen True, visual_und True, image_mode vae_vit,
#   vae_cond_dropout_prob 0.3, ce_weight 1, mse_weight 1,
#   ce_loss_reweighting False, adafactor, lr 1e-5 constant, warmup 10,
#   4096 tokens (now MAX_NUM_TOKENS, default 16384 since 2026-09-28),
#   2 trajectories/device x grad-acc 2 x 4 GPUs = 16 per step.
#
# The single-mode routes have two deliberate deviations from that run:
#   ENABLE_EMA=False and CHECKPOINT_MODEL_DTYPE=bfloat16, which take a saved
#   checkpoint from ~147 GB to ~89 GB.  mse_weight stays at 1 for parity.  Only
#   the generation view contains a generated_image; for the others the MSE term
#   is the graph-connected zero that pretrain_unified_navit.py emits when a
#   logical microbatch has no MSE tokens.
set -euo pipefail

: "${BASE_MODEL_PATH:?Set BASE_MODEL_PATH to the BAGEL-7B-MoT base checkpoint directory}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT for logs and checkpoints}"
: "${ROUTE:?Set ROUTE to direct, tool, text, generation, four_mode_switch, four_mode_without_switch, fl1001_tool, fl1001_answer, fl1001_text, fl1001_generation, fl1001_four_mode_switch, fl1001_four_mode_without_switch or fl1005_four_mode_switch}"

THINKMORPH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "${THINKMORPH_ROOT}/.." && pwd)"
cd "${THINKMORPH_ROOT}"
export PYTHONPATH="${THINKMORPH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

FOUR_MODE_MIXING=False
SINGLE_ROUTE_EXACT_EPOCH=False
case "${ROUTE}" in
  direct)
    # data/unified/visual_search/visual_search_sft_0917/direct, release
    # direct_pid_unique_20260920: one row per pid, 2,097 train rows and 226
    # validation rows, no pid overlap and no exact-image overlap across splits.
    DEFAULT_TRAIN_ROWS=2323
    DEFAULT_VALIDATION_ROWS=0
    TRAIN_CONFIG=data/configs/visual_search_0917_direct_sft.yaml
    VALIDATION_CONFIG=data/configs/visual_search_0917_direct_validation.yaml
    DEFAULT_WANDB_NAME=visual-search-0917-direct-sft
    ;;
  tool)
    # data/unified/visual_search/visual_search_sft_0917/tool: 3,908 train rows
    # (1,804 pids) and 449 validation rows (202 pids), no pid overlap.
    DEFAULT_TRAIN_ROWS=4357
    DEFAULT_VALIDATION_ROWS=0
    TRAIN_CONFIG=data/configs/visual_search_0917_tool_sft.yaml
    VALIDATION_CONFIG=data/configs/visual_search_0917_tool_validation.yaml
    DEFAULT_WANDB_NAME=visual-search-0917-tool-sft
    ;;
  text)
    # data/unified/visual_search/visual_search_sft_0917/text_only: the same
    # 2,097 train / 226 validation pids as answer-only, each with a text CoT.
    # 64 shards per split, one row group each, so no row group is dropped.
    DEFAULT_TRAIN_ROWS=2323
    DEFAULT_VALIDATION_ROWS=0
    TRAIN_CONFIG=data/configs/visual_search_0917_text_sft.yaml
    VALIDATION_CONFIG=data/configs/visual_search_0917_text_validation.yaml
    DEFAULT_WANDB_NAME=visual-search-0917-text-only-sft
    ;;
  generation)
    # data/unified/visual_search/visual_search_sft_0917/generation_only:
    # 2,568 train / 271 validation trajectories (2,319 pids). Every row has one
    # generated_image, so CE covers both assistant segments and MSE the image.
    # The CPU loader check of 2026-09-24 packed every row within 1,529-3,203
    # tokens (0 skipped at 4,096).
    DEFAULT_TRAIN_ROWS=2839
    DEFAULT_VALIDATION_ROWS=0
    TRAIN_CONFIG=data/configs/visual_search_0917_generation_sft.yaml
    VALIDATION_CONFIG=data/configs/visual_search_0917_generation_validation.yaml
    DEFAULT_WANDB_NAME=visual-search-0917-generation-only-sft
    ;;
  fl1001_tool)
    # frozen_lake_sft_1001/tool_only: 1,190 train rows (1,024 pids) and 131
    # validation rows (114 pids), split by maze. Longest row 5,916 tokens.
    DEFAULT_TRAIN_ROWS=1190
    DEFAULT_VALIDATION_ROWS=131
    TRAIN_CONFIG=data/configs/frozen_lake_1001_tool_sft.yaml
    VALIDATION_CONFIG=data/configs/frozen_lake_1001_tool_validation.yaml
    DEFAULT_WANDB_NAME=frozen-lake-1001-tool-sft
    ;;
  fl1001_answer)
    # The answer_only view of a dataset laid out like frozen_lake_sft_1001 (FL1001_ROOT/answer_only, one
    # Parquet file per split), e.g. aurora_depth500_sft_1013 (2026-10-14); the caller passes TRAIN_ROWS and
    # VALIDATION_ROWS.
    : "${TRAIN_ROWS:?Pass the answer_only train row count}"
    VALIDATION_ROWS="${VALIDATION_ROWS:-0}"
    DEFAULT_TRAIN_ROWS="${TRAIN_ROWS}"
    DEFAULT_VALIDATION_ROWS="${VALIDATION_ROWS}"
    TRAIN_CONFIG=data/configs/frozen_lake_1001_answer_sft.yaml
    VALIDATION_CONFIG=data/configs/frozen_lake_1001_answer_validation.yaml
    DEFAULT_WANDB_NAME=frozen-lake-1001-answer-sft
    ;;
  fl1001_text)
    # The text_only view of a dataset laid out like frozen_lake_sft_1001 (FL1001_ROOT/text_only, one Parquet
    # file per split), e.g. counting_sft_1012 (2026-10-14); the caller passes TRAIN_ROWS and VALIDATION_ROWS.
    : "${TRAIN_ROWS:?Pass the text_only train row count}"
    VALIDATION_ROWS="${VALIDATION_ROWS:-0}"
    DEFAULT_TRAIN_ROWS="${TRAIN_ROWS}"
    DEFAULT_VALIDATION_ROWS="${VALIDATION_ROWS}"
    TRAIN_CONFIG=data/configs/frozen_lake_1001_text_sft.yaml
    VALIDATION_CONFIG=data/configs/frozen_lake_1001_text_validation.yaml
    DEFAULT_WANDB_NAME=frozen-lake-1001-text-sft
    ;;
  fl1001_generation)
    # frozen_lake_sft_1001/generation_only: 1,139 train / 126 validation rows,
    # one per pid, each with a generated_image (MSE target). Longest 4,064 tokens.
    DEFAULT_TRAIN_ROWS=1139
    DEFAULT_VALIDATION_ROWS=126
    TRAIN_CONFIG=data/configs/frozen_lake_1001_generation_sft.yaml
    VALIDATION_CONFIG=data/configs/frozen_lake_1001_generation_validation.yaml
    DEFAULT_WANDB_NAME=frozen-lake-1001-generation-sft
    ;;
  fl1005_answer_only|fl1005_text_only|fl1005_tool_only|fl1005_generation_only|fl1005_tool_generation_switch)
    : "${FROZEN_LAKE_SINGLE_TRAIN_ROWS:?Read the verified single-route train row count}"
    : "${FROZEN_LAKE_SINGLE_VALIDATION_ROWS:?Read the verified single-route validation row count}"
    DEFAULT_TRAIN_ROWS="${FROZEN_LAKE_SINGLE_TRAIN_ROWS}"
    DEFAULT_VALIDATION_ROWS="${FROZEN_LAKE_SINGLE_VALIDATION_ROWS}"
    FROZEN_LAKE_SINGLE_MODE="${ROUTE#fl1005_}"
    TRAIN_CONFIG="data/configs/frozen_lake_1005_${FROZEN_LAKE_SINGLE_MODE}_sft.yaml"
    VALIDATION_CONFIG="data/configs/frozen_lake_1005_${FROZEN_LAKE_SINGLE_MODE}_validation.yaml"
    DEFAULT_WANDB_NAME="frozen-lake-1005-${FROZEN_LAKE_SINGLE_MODE}-sft"
    SINGLE_ROUTE_EXACT_EPOCH=True
    FINAL_EVAL_COMMAND="${FINAL_EVAL_COMMAND:-off}"
    ;;
  four_mode_switch|four_mode_without_switch|fl1001_four_mode_switch|fl1001_four_mode_without_switch|fl1005_four_mode_switch)
    # Accepted trajectories per epoch as answer,text,tool,generation,switch.
    # Rows over MAX_NUM_TOKENS packed tokens are skipped at load time and are
    # not counted. At the default 16,384 every row fits (longest: tool 10,912,
    # switch 12,365; runs/0917_5roads/ctx_length_profile/ctx_plan.json); at
    # 4,096 (the v1 run) tool loses 586 train / 59 validation rows and
    # tool_generation_switch 67 / 9, i.e. 2097,2097,3322,2568,379 and
    # 226,226,390,271,59. Every step draws each pool in proportion, so an
    # epoch uses each row about once. The four route pools appear in every
    # accumulation round; the switch pool is sparse (about 0.6 per step).
    # four_mode_without_switch has no switch pool: its count is 0 and its
    # configs have no tool_generation_switch group (667 steps per epoch).
    # fl1001_four_mode_switch: frozen_lake_sft_1001/four_mode_switch, every row
    # within 16,384 (longest: switch 9,079; length_profile.json). Its switch
    # pool is about 1.2 per step, and its Edit->Tool rows carry no image target.
    if [[ "${ROUTE}" == fl1005_four_mode_switch ]]; then
      : "${FOUR_MODE_TRAIN_ROWS:?Read exact pool counts from frozen_lake_sft_1005/training_preflight.json}"
      : "${FOUR_MODE_VALIDATION_ROWS:?Read exact pool counts from frozen_lake_sft_1005/training_preflight.json}"
      switch_rows='[1-9][0-9]*'
    elif [[ "${ROUTE}" == fl1001_four_mode_without_switch ]]; then
      # Four route pools of a dataset laid out like frozen_lake_sft_1001 (one Parquet
      # file per pool) without a switch pool, e.g. aurora_depth500_sft_1013
      # (2026-10-13); the caller passes the exact counts, switch 0.
      : "${FOUR_MODE_TRAIN_ROWS:?Pass the four pool counts and switch 0, e.g. from four_mode_without_switch/summary.json}"
      FOUR_MODE_VALIDATION_ROWS="${FOUR_MODE_VALIDATION_ROWS:-1,1,1,1,0}"
      switch_rows='0'
    elif [[ "${ROUTE}" == fl1001_four_mode_switch ]]; then
      FOUR_MODE_TRAIN_ROWS="${FOUR_MODE_TRAIN_ROWS:-1349,1126,1190,1139,378}"
      FOUR_MODE_VALIDATION_ROWS="${FOUR_MODE_VALIDATION_ROWS:-150,125,131,126,45}"
      switch_rows='[1-9][0-9]*'
    elif [[ "${ROUTE}" == four_mode_switch ]]; then
      FOUR_MODE_TRAIN_ROWS="${FOUR_MODE_TRAIN_ROWS:-2323,2323,4357,2839,514}"
      FOUR_MODE_VALIDATION_ROWS="${FOUR_MODE_VALIDATION_ROWS:-226,226,449,271,68}"
      switch_rows='[1-9][0-9]*'
    else
      FOUR_MODE_TRAIN_ROWS="${FOUR_MODE_TRAIN_ROWS:-2323,2323,4357,2839,0}"
      FOUR_MODE_VALIDATION_ROWS="${FOUR_MODE_VALIDATION_ROWS:-226,226,449,271,0}"
      switch_rows='0'
    fi
    # r > 0 moves answer/text quotas from the start of each epoch to its end
    # (1 - r to 1 + r, same epoch totals). 0 keeps the mixture uniform.
    FOUR_MODE_SHORT_RAMP="${FOUR_MODE_SHORT_RAMP:-0}"
    for rows in "${FOUR_MODE_TRAIN_ROWS}" "${FOUR_MODE_VALIDATION_ROWS}"; do
      if [[ ! "${rows}" =~ ^[1-9][0-9]*(,[1-9][0-9]*){3},${switch_rows}$ ]]; then
        echo "${ROUTE} rows must be answer,text,tool,generation,switch (four positive integers, switch ${switch_rows}), got '${rows}'" >&2
        exit 2
      fi
    done
    DEFAULT_TRAIN_ROWS=$(( ${FOUR_MODE_TRAIN_ROWS//,/+} ))
    DEFAULT_VALIDATION_ROWS=$(( ${FOUR_MODE_VALIDATION_ROWS//,/+} ))
    if [[ "${ROUTE}" == fl1005_four_mode_switch ]]; then
      TRAIN_CONFIG=data/configs/frozen_lake_1005_four_mode_switch_sft.yaml
      VALIDATION_CONFIG=data/configs/frozen_lake_1005_four_mode_switch_validation.yaml
      DEFAULT_WANDB_NAME=frozen-lake-1005-four-mode-switch-sft
    elif [[ "${ROUTE}" == fl1001_four_mode_without_switch ]]; then
      TRAIN_CONFIG=data/configs/frozen_lake_1001_four_mode_without_switch_sft.yaml
      VALIDATION_CONFIG=data/configs/frozen_lake_1001_four_mode_without_switch_validation.yaml
      DEFAULT_WANDB_NAME=frozen-lake-1001-four-mode-without-switch-sft
    elif [[ "${ROUTE}" == fl1001_four_mode_switch ]]; then
      TRAIN_CONFIG=data/configs/frozen_lake_1001_four_mode_switch_sft.yaml
      VALIDATION_CONFIG=data/configs/frozen_lake_1001_four_mode_switch_validation.yaml
      DEFAULT_WANDB_NAME=frozen-lake-1001-four-mode-switch-sft
    else
      TRAIN_CONFIG=data/configs/visual_search_0917_${ROUTE}_sft.yaml
      VALIDATION_CONFIG=data/configs/visual_search_0917_${ROUTE}_validation.yaml
      DEFAULT_WANDB_NAME=visual-search-0917-${ROUTE//_/-}-sft
    fi
    FOUR_MODE_MIXING=True
    FINAL_EVAL_COMMAND="${FINAL_EVAL_COMMAND:-off}"
    ;;
  *)
    echo "ROUTE must be direct, tool, text, generation, four_mode_switch, four_mode_without_switch, fl1001_tool, fl1001_answer, fl1001_text, fl1001_generation, fl1001_four_mode_switch, fl1001_four_mode_without_switch or fl1005_four_mode_switch, got '${ROUTE}'" >&2
    exit 2
    ;;
esac

NUM_GPUS="${NUM_GPUS:-4}"
FOUR_MODE_MIXING="${FOUR_MODE_MIXING:-False}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${NUM_GPUS}}"
NUM_SHARD="${NUM_SHARD:-${NUM_GPUS}}"
# User 2026-11-02: default 4 trajectories per rank in one packed forward, no accumulation (16 per step).
TRAJECTORIES_PER_DEVICE_STEP="${TRAJECTORIES_PER_DEVICE_STEP:-4}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
TRAIN_ROWS="${TRAIN_ROWS:-${DEFAULT_TRAIN_ROWS}}"
VALIDATION_ROWS="${VALIDATION_ROWS:-${DEFAULT_VALIDATION_ROWS}}"
NUM_EPOCHS="${NUM_EPOCHS:-3}"

GLOBAL_TRAJECTORIES_PER_STEP=$((
  NUM_GPUS * TRAJECTORIES_PER_DEVICE_STEP * GRADIENT_ACCUMULATION_STEPS
))
EPOCH_STEPS=$((
  (TRAIN_ROWS + GLOBAL_TRAJECTORIES_PER_STEP - 1) / GLOBAL_TRAJECTORIES_PER_STEP
))
TOTAL_STEPS_GIVEN="${TOTAL_STEPS:-}"
TOTAL_STEPS="${TOTAL_STEPS:-$(( EPOCH_STEPS * NUM_EPOCHS ))}"
# One checkpoint per epoch; pretrain_unified_navit.py keeps only the last and
# the best-validation checkpoint, so three epochs cost at most two on disk.
SAVE_EVERY="${SAVE_EVERY:-${EPOCH_STEPS}}"
# User 2026-11-04: no validation split, every row is training data, so nothing is validated. checkpoints/best then
# follows the last saved step. The validation rows and configs passed below are unused while this is 0.
VALIDATION_STEPS="${VALIDATION_STEPS:-0}"
OPTIMIZER="${OPTIMIZER:-adafactor}"
TEXT_COND_DROPOUT="${TEXT_COND_DROPOUT:-0}"
VIT_COND_DROPOUT="${VIT_COND_DROPOUT:-0}"
VAE_COND_DROPOUT="${VAE_COND_DROPOUT:-0.3}"
PYTHON_BIN="${PYTHON_BIN:-python}"
AUTO_RESUME="${AUTO_RESUME:-True}"
# Weights a run without checkpoints starts from: the base model by default, or a
# finetuned checkpoint directory (its model.safetensors; the loader falls back to
# it when ema.safetensors is absent). Configs, VAE and tokenizer still come from
# BASE_MODEL_PATH, and a run that has checkpoints resumes from its own last one.
INIT_CHECKPOINT="${INIT_CHECKPOINT:-${BASE_MODEL_PATH}}"
if [[ ! -f "${INIT_CHECKPOINT}/ema.safetensors" && ! -f "${INIT_CHECKPOINT}/model.safetensors" ]]; then
  echo "INIT_CHECKPOINT ${INIT_CHECKPOINT} has neither ema.safetensors nor model.safetensors" >&2
  exit 2
fi
# Packed-token limit per trajectory (expected, per-sample and per-batch alike).
# 16,384 for every training from 2026-09-28 (user decision; the unified model
# visual_search_0917_four_mode_switch_ctx16k was trained so, peak ~70 GB per
# H100). Earlier runs used 4,096. Longer rows are skipped at load time, so
# another limit also needs the matching FOUR_MODE_*_ROWS.
MAX_NUM_TOKENS="${MAX_NUM_TOKENS:-16384}"
if [[ ! "${MAX_NUM_TOKENS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "MAX_NUM_TOKENS must be a positive integer, got '${MAX_NUM_TOKENS}'" >&2
  exit 2
fi
if [[ "${ROUTE}" == fl1005_* ]]; then
  if [[ "${NUM_GPUS}" != 4 || "${NPROC_PER_NODE}" != 4 || "${NUM_SHARD}" != 4 ||
        "${TRAJECTORIES_PER_DEVICE_STEP}" != 2 || "${GRADIENT_ACCUMULATION_STEPS}" != 2 ||
        "${MAX_NUM_TOKENS}" != 16384 || "${FOUR_MODE_SHORT_RAMP:-0}" != 0 ||
        "${TRAIN_ROWS}" != "${DEFAULT_TRAIN_ROWS}" || "${VALIDATION_ROWS}" != "${DEFAULT_VALIDATION_ROWS}" ]]; then
    echo 'Frozen Lake 1005 requires its preflight-verified 4-rank/2-slot/2-accum, 16384-token, exact-row geometry.' >&2
    exit 2
  fi
  if [[ "${ROUTE}" == fl1005_four_mode_switch ]] && (( TRAIN_ROWS % 16 != 0 || VALIDATION_ROWS % 8 != 0 )); then
    echo 'Frozen Lake 1005 physical pool totals must form complete optimizer and validation steps.' >&2
    exit 2
  fi
fi
WANDB_NAME="${WANDB_NAME:-${DEFAULT_WANDB_NAME}}"

# pretrain_unified_navit.py keeps checkpoints/best pointing at the step with
# the lowest validation loss.
#
# KEEP_EPOCH_WEIGHTS keeps model.safetensors for every saved step, not only
# last and best, so a non-best epoch can still be evaluated by hand. Only the
# resume-only files are reclaimed, so auto-resume still finds a complete `last`.
#
# CHECKPOINT_EVAL_COMMAND is the trainer's per-checkpoint hook and is off by
# default. FINAL_EVAL_COMMAND, also off by default, runs once after training and
# gets the best checkpoint's directory, its step and 1 as arguments.
KEEP_EPOCH_WEIGHTS="${KEEP_EPOCH_WEIGHTS:-True}"
CHECKPOINT_EVAL_COMMAND="${CHECKPOINT_EVAL_COMMAND:-}"
FINAL_EVAL_COMMAND="${FINAL_EVAL_COMMAND:-off}"
if [[ "${FINAL_EVAL_COMMAND}" == off ]]; then
  FINAL_EVAL_COMMAND=""
fi

# 8 trajectories per device-step across all GPUs (2 x 2 accumulation, or shuffle_pack), or since 2026-11-02 16 in
# one round (4 per rank, no accumulation: 16 per optimizer step either way)
if ! [[ "$(( NUM_GPUS * TRAJECTORIES_PER_DEVICE_STEP ))" -eq 8 ||
        ( "$(( NUM_GPUS * TRAJECTORIES_PER_DEVICE_STEP ))" -eq 16 && "${GRADIENT_ACCUMULATION_STEPS}" -eq 1 ) ]]; then
  echo "This experiment requires 8 trajectories per device-step across all GPUs, or 16 with no accumulation" >&2
  exit 2
fi

# VIT_TRANSFORM=max,min,stride (empty by default) trains with that ViT resize instead of the configs' own
# vit_image_transform_args: both configs are copied to ${OUTPUT_ROOT}/configs/ with every group's ViT transform
# replaced, and the copies are used (Counting 10-13: 518,224,14, user decision "计数数据的 vit 可以用更大分辨率").
VIT_TRANSFORM="${VIT_TRANSFORM:-}"
if [[ -n "${VIT_TRANSFORM}" ]]; then
  if [[ ! "${VIT_TRANSFORM}" =~ ^[1-9][0-9]*,[1-9][0-9]*,[1-9][0-9]*$ ]]; then
    echo "VIT_TRANSFORM must be max,min,stride, got '${VIT_TRANSFORM}'" >&2
    exit 2
  fi
  mkdir -p "${OUTPUT_ROOT}/configs"
  for which in TRAIN_CONFIG VALIDATION_CONFIG; do
    src="${!which}"
    dst="${OUTPUT_ROOT}/configs/$(basename "${src%.yaml}")_vit${VIT_TRANSFORM//,/_}.yaml"
    "${PYTHON_BIN}" - "${src}" "${dst}" "${VIT_TRANSFORM}" <<'PY' || exit 2
import sys, yaml
src, dst, spec = sys.argv[1:]
vmax, vmin, stride = map(int, spec.split(","))
config = yaml.safe_load(open(src))
groups = [g for g in config.values() if isinstance(g, dict) and "vit_image_transform_args" in g]
if not groups or len(groups) != len(config):
    sys.exit(f"{src}: every group needs vit_image_transform_args")
for group in groups:
    group["vit_image_transform_args"] = {"image_stride": stride, "max_image_size": vmax, "min_image_size": vmin}
text = f"# {src} with ViT transform {spec} (VIT_TRANSFORM)\n" + yaml.safe_dump(config, sort_keys=False)
try:
    same = open(dst).read() == text
except FileNotFoundError:
    same = False
if not same:
    open(dst, "w").write(text)
PY
    printf -v "${which}" '%s' "${dst}"
  done
  echo "vit_transform=${VIT_TRANSFORM} (configs rewritten under ${OUTPUT_ROOT}/configs)"
fi

echo "route=${ROUTE}"
echo "train_config=${TRAIN_CONFIG} validation_config=${VALIDATION_CONFIG}"
echo "cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-<unset>} master_port=${MASTER_PORT:-29643}"
echo "train_rows=${TRAIN_ROWS} epoch_steps=${EPOCH_STEPS} num_epochs=${NUM_EPOCHS}"
FOUR_MODE_ARGS=()
if [[ "${FOUR_MODE_MIXING}" == True ]]; then
  echo "${ROUTE} rows answer,text,tool,generation,switch: train=${FOUR_MODE_TRAIN_ROWS} validation=${FOUR_MODE_VALIDATION_ROWS} short_ramp=${FOUR_MODE_SHORT_RAMP}"
  FOUR_MODE_ARGS=(
    --four_mode_train_rows "${FOUR_MODE_TRAIN_ROWS}"
    --four_mode_validation_rows "${FOUR_MODE_VALIDATION_ROWS}"
    --four_mode_short_ramp "${FOUR_MODE_SHORT_RAMP}"
  )
fi
# FOUR_MODE_SAMPLER (2026-10-31): stratified (default; per-step route quotas proportional to the pools) or
# shuffle_pack (each rank packs a random permutation of all its rows into one pack of at most SHUFFLE_PACK_TOKENS
# per accumulation round, no route quotas; needs PACK_TRAJECTORIES=True, VALIDATION_STEPS=0 and an explicit
# TOTAL_STEPS, since an epoch is no longer a fixed number of steps).
FOUR_MODE_SAMPLER="${FOUR_MODE_SAMPLER:-stratified}"
SHUFFLE_PACK_TOKENS="${SHUFFLE_PACK_TOKENS:-32768}"
if [[ ! "${FOUR_MODE_SAMPLER}" =~ ^(stratified|shuffle_pack)$ || ! "${SHUFFLE_PACK_TOKENS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "FOUR_MODE_SAMPLER must be stratified or shuffle_pack and SHUFFLE_PACK_TOKENS a positive integer" >&2
  exit 2
fi
if [[ "${FOUR_MODE_SAMPLER}" == shuffle_pack ]]; then
  if [[ "${FOUR_MODE_MIXING}" != True || "${PACK_TRAJECTORIES:-False}" != True || "${VALIDATION_STEPS}" != 0 ||
        -z "${TOTAL_STEPS_GIVEN}" ]]; then
    echo "shuffle_pack needs a four-mode ROUTE, PACK_TRAJECTORIES=True, VALIDATION_STEPS=0 and TOTAL_STEPS" >&2
    exit 2
  fi
fi
if [[ "${FOUR_MODE_MIXING}" == True ]]; then
  FOUR_MODE_ARGS+=(--four_mode_sampler "${FOUR_MODE_SAMPLER}" --shuffle_pack_tokens "${SHUFFLE_PACK_TOKENS}")
  [[ -n "${SHUFFLE_PACK_ONLY_MODE:-}" ]] && FOUR_MODE_ARGS+=(--shuffle_pack_only_mode "${SHUFFLE_PACK_ONLY_MODE}")
  echo "four_mode_sampler=${FOUR_MODE_SAMPLER} shuffle_pack_tokens=${SHUFFLE_PACK_TOKENS}"
fi
if [[ "${SINGLE_ROUTE_EXACT_EPOCH}" == True ]]; then
  FOUR_MODE_ARGS+=(
    --single_route_exact_epoch True
    --single_route_train_rows "${TRAIN_ROWS}"
    --single_route_validation_rows "${VALIDATION_ROWS}"
  )
fi
# CE_NORMALIZATION (packed four-mode runs): token (default), route, route_decision, token_answer_route or
# token_answer_span (the answer_only answer marked in the data: answer_from; pretrain_unified_navit.py).
CE_NORMALIZATION="${CE_NORMALIZATION:-token}"
if [[ ! "${CE_NORMALIZATION}" =~ ^(token|route|route_decision|token_answer_route|token_answer_span)$ ]]; then
  echo "CE_NORMALIZATION must be token, route, route_decision, token_answer_route or token_answer_span, got '${CE_NORMALIZATION}'" >&2
  exit 2
fi
echo "four_mode_mixing=${FOUR_MODE_MIXING} ce_normalization=${CE_NORMALIZATION} ce_weight=${CE_WEIGHT:-1} mse_weight=${MSE_WEIGHT:-1}"
echo "total_steps=${TOTAL_STEPS} save_every=${SAVE_EVERY} validation_steps=${VALIDATION_STEPS}"
# PACK_TRAJECTORIES=True runs each rank's trajectories of an optimizer step in packed forwards of at most
# PACK_MAX_TOKENS tokens with the objective of the independent-slot loop (train/trajectory_packing.py);
# PACK_CHECK=True only compares the two paths on the first step and exits (logs/pack_check.json).
PACK_TRAJECTORIES="${PACK_TRAJECTORIES:-True}"  # default True since 2026-11-02 (the 4 x 1 set-up); was False
PACK_MAX_TOKENS="${PACK_MAX_TOKENS:-32768}"
PACK_CHECK="${PACK_CHECK:-False}"
# SAVE_STEPS (comma-separated optimizer steps, empty by default): write and keep checkpoints only there and at
# the end of the run, still validating at every SAVE_EVERY boundary (pretrain_unified_navit.py --save_steps).
SAVE_STEPS="${SAVE_STEPS:-}"
if [[ -n "${SAVE_STEPS}" && ! "${SAVE_STEPS}" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]]; then
  echo "SAVE_STEPS must be comma-separated positive steps, got '${SAVE_STEPS}'" >&2
  exit 2
fi
if [[ ! "${PACK_TRAJECTORIES}" =~ ^(True|False)$ || ! "${PACK_CHECK}" =~ ^(True|False)$ || ! "${PACK_MAX_TOKENS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "PACK_TRAJECTORIES/PACK_CHECK must be True or False and PACK_MAX_TOKENS a positive integer" >&2
  exit 2
fi
echo "max_num_tokens=${MAX_NUM_TOKENS}"
echo "pack_trajectories=${PACK_TRAJECTORIES} pack_max_tokens=${PACK_MAX_TOKENS} pack_check=${PACK_CHECK}"
echo "save_steps=${SAVE_STEPS:-<every save_every>}"
echo "keep_epoch_weights=${KEEP_EPOCH_WEIGHTS}"
echo "init_checkpoint=${INIT_CHECKPOINT}"
echo "checkpoint_eval_command=${CHECKPOINT_EVAL_COMMAND:-<disabled>}"
echo "final_eval_command=${FINAL_EVAL_COMMAND:-<disabled>}"

"${PYTHON_BIN}" -m torch.distributed.run \
  --nnodes=1 \
  --node_rank=0 \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_addr=127.0.0.1 \
  --master_port="${MASTER_PORT:-29643}" \
  train/pretrain_unified_navit.py \
  --dataset_config_file "${TRAIN_CONFIG}" \
  --validation_dataset_config_file "${VALIDATION_CONFIG}" \
  --distributed_validation True \
  --validation_steps "${VALIDATION_STEPS}" \
  --model_path "${BASE_MODEL_PATH}" \
  --resume_from "${INIT_CHECKPOINT}" \
  --auto_resume "${AUTO_RESUME}" \
  --resume_model_only True \
  --finetune_from_hf True \
  --finetune_from_ema True \
  --layer_module Qwen2MoTDecoderLayer \
  --visual_gen True \
  --visual_und True \
  --freeze_vit True \
  --freeze_vae True \
  --text_cond_dropout_prob "${TEXT_COND_DROPOUT}" \
  --vit_cond_dropout_prob "${VIT_COND_DROPOUT}" \
  --vae_cond_dropout_prob "${VAE_COND_DROPOUT}" \
  --enable_ema "${ENABLE_EMA:-False}" \
  --checkpoint_model_dtype "${CHECKPOINT_MODEL_DTYPE:-bfloat16}" \
  --optimizer "${OPTIMIZER}" \
  --global_seed "${GLOBAL_SEED:-4396}" \
  --data_seed "${DATA_SEED:-42}" \
  --lr "${LR:-1e-5}" \
  --warmup_steps 10 \
  --lr_scheduler "${LR_SCHEDULER:-constant}" \
  --min_lr "${MIN_LR:-1e-7}" \
  --ce_weight "${CE_WEIGHT:-1}" \
  --mse_weight "${MSE_WEIGHT:-1}" \
  --four_mode_mixing "${FOUR_MODE_MIXING}" \
  ${FOUR_MODE_ARGS[@]+"${FOUR_MODE_ARGS[@]}"} \
  --ce_loss_reweighting "${CE_LOSS_REWEIGHTING:-False}" \
  --max_train_loss "${MAX_TRAIN_LOSS:-1000}" \
  --max_unclipped_grad_norm "${MAX_UNCLIPPED_GRAD_NORM:-10000}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --trajectories_per_device_step "${TRAJECTORIES_PER_DEVICE_STEP}" \
  --total_steps "${TOTAL_STEPS}" \
  --save_every "${SAVE_EVERY}" \
  --save_steps "${SAVE_STEPS}" \
  --save_at_end "${SAVE_AT_END:-True}" \
  --keep_epoch_weights "${KEEP_EPOCH_WEIGHTS}" \
  --checkpoint_eval_command "${CHECKPOINT_EVAL_COMMAND}" \
  --log_every "${LOG_EVERY:-10}" \
  --num_workers "${NUM_WORKERS:-1}" \
  --prefetch_factor "${PREFETCH_FACTOR:-2}" \
  --max_num_samples_per_batch 1 \
  --expected_num_tokens "${MAX_NUM_TOKENS}" \
  --max_num_tokens_per_sample "${MAX_NUM_TOKENS}" \
  --max_num_tokens "${MAX_NUM_TOKENS}" \
  --use_flex False \
  --pack_trajectories "${PACK_TRAJECTORIES}" \
  --pack_max_tokens "${PACK_MAX_TOKENS}" \
  --pack_check "${PACK_CHECK}" \
  --ce_normalization "${CE_NORMALIZATION}" \
  --max_latent_size 64 \
  --num_shard "${NUM_SHARD}" \
  --sharding_strategy "${SHARDING_STRATEGY:-HYBRID_SHARD}" \
  --pack_by_round "${PACK_BY_ROUND:-False}" \
  --backward_prefetch "${BACKWARD_PREFETCH:-BACKWARD_PRE}" \
  --wandb_offline True \
  --wandb_name "${WANDB_NAME}" \
  --results_dir "${OUTPUT_ROOT}/logs" \
  --checkpoint_dir "${OUTPUT_ROOT}/checkpoints"

# Reached only when torchrun exits cleanly (set -e). Evaluations that run
# after training in the same allocation, or as dependent jobs, read this to
# know the run really finished rather than that some checkpoint exists.
"${PYTHON_BIN}" - "${OUTPUT_ROOT}" "${TOTAL_STEPS}" "${ROUTE}" <<'PY'
import datetime, json, os, sys
from pathlib import Path
root, total_steps, route = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
state = json.loads((root / "checkpoints" / "checkpoint_state.json").read_text())
record = {
    "finished_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "route": route,
    "total_steps": total_steps,
    "checkpoint_state": state,
}
tmp = root / ".training_complete.json.tmp"
tmp.write_text(json.dumps(record, indent=2) + "\n")
os.replace(tmp, root / "training_complete.json")
print(f"training_complete={root / 'training_complete.json'} last_step={state.get('last_step')} best_step={state.get('best_step')}")
PY

# Reached only when torchrun exits cleanly (set -e).
if [[ -n "${FINAL_EVAL_COMMAND}" ]]; then
  best_dir="$(readlink -f "${OUTPUT_ROOT}/checkpoints/best" || true)"
  best_step="$(basename "${best_dir:-none}")"
  if [[ -f "${best_dir}/model.safetensors" && "${best_step}" =~ ^[0-9]+$ ]]; then
    ${FINAL_EVAL_COMMAND} "${best_dir}" "$((10#${best_step}))" 1 || \
      echo "final evaluation failed for best step ${best_step}" >&2
  else
    echo "No best checkpoint with weights under ${OUTPUT_ROOT}/checkpoints; final evaluation skipped" >&2
  fi
fi
