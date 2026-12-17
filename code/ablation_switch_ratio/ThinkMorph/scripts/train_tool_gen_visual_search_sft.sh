#!/usr/bin/env bash
set -euo pipefail

: "${BASE_MODEL_PATH:?Set BASE_MODEL_PATH to the BAGEL-7B-MoT base checkpoint directory}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT for logs and checkpoints}"

THINKMORPH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "${THINKMORPH_ROOT}/.." && pwd)"
cd "${THINKMORPH_ROOT}"
export PYTHONPATH="${THINKMORPH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VISUAL_SEARCH_TOOL_GEN_TRAIN_DIR="${VISUAL_SEARCH_TOOL_GEN_TRAIN_DIR:-${PROJECT_ROOT}/data/unified/visual_search_sft_canonical_adaeval/tool_gen_capability/train}"
export VISUAL_SEARCH_TOOL_GEN_TRAIN_PARQUET_INFO="${VISUAL_SEARCH_TOOL_GEN_TRAIN_PARQUET_INFO:-${PROJECT_ROOT}/data/unified/visual_search_sft_canonical_adaeval/tool_gen_capability/parquet_info/tool_gen_capability_train.json}"
export VISUAL_SEARCH_TOOL_GEN_VALIDATION_DIR="${VISUAL_SEARCH_TOOL_GEN_VALIDATION_DIR:-${PROJECT_ROOT}/data/unified/visual_search_sft_canonical_adaeval/tool_gen_capability/validation}"
export VISUAL_SEARCH_TOOL_GEN_VALIDATION_PARQUET_INFO="${VISUAL_SEARCH_TOOL_GEN_VALIDATION_PARQUET_INFO:-${PROJECT_ROOT}/data/unified/visual_search_sft_canonical_adaeval/tool_gen_capability/parquet_info/tool_gen_capability_validation.json}"

NUM_GPUS="${NUM_GPUS:-4}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${NUM_GPUS}}"
NUM_SHARD="${NUM_SHARD:-${NUM_GPUS}}"
TRAJECTORIES_PER_DEVICE_STEP="${TRAJECTORIES_PER_DEVICE_STEP:-2}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
# 10,889 after the direct trajectories were dropped; the old 17,180 outlived the
# corpus and only ever mattered when the caller left TOTAL_STEPS unset.
TRAIN_ROWS="${TRAIN_ROWS:-10889}"
# One epoch by default: validation CE rose at every later epoch of the 3-epoch
# run (0.7054 -> 0.7307 -> 0.8417) while training CE kept falling, so epochs two
# and three only memorised.
NUM_EPOCHS="${NUM_EPOCHS:-1}"
GLOBAL_TRAJECTORIES_PER_STEP=$((
  NUM_GPUS * TRAJECTORIES_PER_DEVICE_STEP * GRADIENT_ACCUMULATION_STEPS
))
EPOCH_STEPS=$((
  (TRAIN_ROWS + GLOBAL_TRAJECTORIES_PER_STEP - 1) / GLOBAL_TRAJECTORIES_PER_STEP
))
TOTAL_STEPS="${TOTAL_STEPS:-$(( EPOCH_STEPS * NUM_EPOCHS ))}"
SAVE_EVERY="${SAVE_EVERY:-${EPOCH_STEPS}}"
VALIDATION_STEPS="${VALIDATION_STEPS:-239}"
OPTIMIZER="${OPTIMIZER:-adafactor}"
TEXT_COND_DROPOUT="${TEXT_COND_DROPOUT:-0}"
VIT_COND_DROPOUT="${VIT_COND_DROPOUT:-0}"
VAE_COND_DROPOUT="${VAE_COND_DROPOUT:-0.3}"
PYTHON_BIN="${PYTHON_BIN:-python}"
AUTO_RESUME="${AUTO_RESUME:-True}"

if [[ "$(( NUM_GPUS * TRAJECTORIES_PER_DEVICE_STEP ))" -ne 8 ]]; then
  echo "This experiment requires 8 trajectories per device-step across all GPUs" >&2
  exit 2
fi

"${PYTHON_BIN}" -m torch.distributed.run \
  --nnodes=1 \
  --node_rank=0 \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_addr=127.0.0.1 \
  --master_port="${MASTER_PORT:-29640}" \
  train/pretrain_unified_navit.py \
  --dataset_config_file data/configs/tool_gen_visual_search_sft.yaml \
  --validation_dataset_config_file data/configs/tool_gen_visual_search_validation.yaml \
  --distributed_validation True \
  --validation_steps "${VALIDATION_STEPS}" \
  --model_path "${BASE_MODEL_PATH}" \
  --resume_from "${BASE_MODEL_PATH}" \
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
  --lr 1e-5 \
  --warmup_steps 10 \
  --lr_scheduler constant \
  --ce_weight 1 \
  --mse_weight 1 \
  --ce_loss_reweighting "${CE_LOSS_REWEIGHTING:-True}" \
  --max_train_loss "${MAX_TRAIN_LOSS:-1000}" \
  --max_unclipped_grad_norm "${MAX_UNCLIPPED_GRAD_NORM:-10000}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --trajectories_per_device_step "${TRAJECTORIES_PER_DEVICE_STEP}" \
  --total_steps "${TOTAL_STEPS}" \
  --save_every "${SAVE_EVERY}" \
  --save_at_end "${SAVE_AT_END:-True}" \
  --log_every "${LOG_EVERY:-10}" \
  --num_workers "${NUM_WORKERS:-1}" \
  --max_num_samples_per_batch 1 \
  --expected_num_tokens 4096 \
  --max_num_tokens_per_sample 4096 \
  --max_num_tokens 4096 \
  --use_flex False \
  --max_latent_size 64 \
  --num_shard "${NUM_SHARD}" \
  --backward_prefetch "${BACKWARD_PREFETCH:-BACKWARD_PRE}" \
  --wandb_offline True \
  --wandb_name tool-gen-visual-search-sft \
  --results_dir "${OUTPUT_ROOT}/logs" \
  --checkpoint_dir "${OUTPUT_ROOT}/checkpoints"
