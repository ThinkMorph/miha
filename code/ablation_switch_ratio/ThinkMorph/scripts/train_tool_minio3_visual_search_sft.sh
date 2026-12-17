#!/usr/bin/env bash
set -euo pipefail

: "${BASE_MODEL_PATH:?Set BASE_MODEL_PATH to the BAGEL-7B-MoT base checkpoint directory}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT for logs and checkpoints}"

THINKMORPH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "${THINKMORPH_ROOT}/.." && pwd)"
cd "${THINKMORPH_ROOT}"
export PYTHONPATH="${THINKMORPH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VISUAL_SEARCH_TOOL_MINIO3_TRAIN_DIR="${VISUAL_SEARCH_TOOL_MINIO3_TRAIN_DIR:-${PROJECT_ROOT}/data/unified/visual_search_sft_canonical_adaeval/tool_minio3/train}"
export VISUAL_SEARCH_TOOL_MINIO3_TRAIN_PARQUET_INFO="${VISUAL_SEARCH_TOOL_MINIO3_TRAIN_PARQUET_INFO:-${PROJECT_ROOT}/data/unified/visual_search_sft_canonical_adaeval/tool_minio3/parquet_info/tool_minio3_train.json}"
export VISUAL_SEARCH_TOOL_MINIO3_VALIDATION_DIR="${VISUAL_SEARCH_TOOL_MINIO3_VALIDATION_DIR:-${PROJECT_ROOT}/data/unified/visual_search_sft_canonical_adaeval/tool_minio3/validation}"
export VISUAL_SEARCH_TOOL_MINIO3_VALIDATION_PARQUET_INFO="${VISUAL_SEARCH_TOOL_MINIO3_VALIDATION_PARQUET_INFO:-${PROJECT_ROOT}/data/unified/visual_search_sft_canonical_adaeval/tool_minio3/parquet_info/tool_minio3_validation.json}"

NUM_GPUS="${NUM_GPUS:-4}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${NUM_GPUS}}"
NUM_SHARD="${NUM_SHARD:-${NUM_GPUS}}"
TRAJECTORIES_PER_DEVICE_STEP="${TRAJECTORIES_PER_DEVICE_STEP:-2}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
TRAIN_ROWS=4598
GLOBAL_TRAJECTORIES_PER_STEP=$((
  NUM_GPUS * TRAJECTORIES_PER_DEVICE_STEP * GRADIENT_ACCUMULATION_STEPS
))
EPOCH_STEPS=$((
  (TRAIN_ROWS + GLOBAL_TRAJECTORIES_PER_STEP - 1) / GLOBAL_TRAJECTORIES_PER_STEP
))
TOTAL_STEPS="${TOTAL_STEPS:-$(( EPOCH_STEPS * 3 ))}"
SAVE_EVERY="${SAVE_EVERY:-${EPOCH_STEPS}}"
VALIDATION_STEPS="${VALIDATION_STEPS:-64}"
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
  --master_port="${MASTER_PORT:-29642}" \
  train/pretrain_unified_navit.py \
  --dataset_config_file data/configs/tool_minio3_visual_search_sft.yaml \
  --validation_dataset_config_file data/configs/tool_minio3_visual_search_validation.yaml \
  --distributed_validation True \
  --validation_steps "${VALIDATION_STEPS}" \
  --model_path "${BASE_MODEL_PATH}" \
  --resume_from "${BASE_MODEL_PATH}" \
  --auto_resume "${AUTO_RESUME}" \
  --resume_model_only True \
  --finetune_from_hf True \
  --finetune_from_ema True \
  --layer_module Qwen2MoTDecoderLayer \
  --visual_gen False \
  --visual_und True \
  --freeze_vit True \
  --freeze_vae True \
  --text_cond_dropout_prob 0 \
  --vit_cond_dropout_prob 0 \
  --vae_cond_dropout_prob 0 \
  --enable_ema "${ENABLE_EMA:-False}" \
  --checkpoint_model_dtype "${CHECKPOINT_MODEL_DTYPE:-bfloat16}" \
  --optimizer "${OPTIMIZER:-adafactor}" \
  --lr 1e-5 \
  --warmup_steps 10 \
  --lr_scheduler constant \
  --ce_weight 1 \
  --mse_weight 0 \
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
  --wandb_name tool-minio3-visual-search-sft \
  --results_dir "${OUTPUT_ROOT}/logs" \
  --checkpoint_dir "${OUTPUT_ROOT}/checkpoints"
