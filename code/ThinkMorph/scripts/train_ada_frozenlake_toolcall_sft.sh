#!/usr/bin/env bash
set -euo pipefail

# Required on Bridge2:
#   BASE_MODEL_PATH=/path/to/BAGEL-7B-MoT
#   OUTPUT_ROOT=/path/to/output
# Optional distributed overrides:
#   NNODES=1 NODE_RANK=0 NPROC_PER_NODE=8 MASTER_ADDR=localhost MASTER_PORT=29500
# Optional experiment overrides:
#   TOTAL_STEPS=200 SAVE_EVERY=100 VALIDATION_STEPS=8 LR=5e-6 NUM_WORKERS=1
#   EXPECTED_TOKENS=6144 MAX_TOKENS=12288 MAX_TOKENS_PER_SAMPLE=6144

: "${BASE_MODEL_PATH:?Set BASE_MODEL_PATH to the BAGEL/ThinkMorph base checkpoint directory}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT for logs and checkpoints}"

THINKMORPH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "${THINKMORPH_ROOT}/.." && pwd)"
cd "${THINKMORPH_ROOT}"
export PYTHONPATH="${THINKMORPH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export ADA_FROZENLAKE_TRAIN_DIR="${ADA_FROZENLAKE_TRAIN_DIR:-${PROJECT_ROOT}/data/unified/ada_frozenlake_sft/train}"
export ADA_FROZENLAKE_PARQUET_INFO="${ADA_FROZENLAKE_PARQUET_INFO:-${PROJECT_ROOT}/data/unified/ada_frozenlake_sft/parquet_info/ada_frozenlake_train.json}"
export ADA_FROZENLAKE_VALIDATION_DIR="${ADA_FROZENLAKE_VALIDATION_DIR:-${PROJECT_ROOT}/data/unified/ada_frozenlake_sft/test}"
export ADA_FROZENLAKE_VALIDATION_PARQUET_INFO="${ADA_FROZENLAKE_VALIDATION_PARQUET_INFO:-${PROJECT_ROOT}/data/unified/ada_frozenlake_sft/parquet_info/ada_frozenlake_validation.json}"

NNODES_VALUE="${NNODES:-1}"
NODE_RANK_VALUE="${NODE_RANK:-0}"
NPROC_PER_NODE_VALUE="${NPROC_PER_NODE:-8}"
MASTER_ADDR_VALUE="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT_VALUE="${MASTER_PORT:-29500}"
NUM_SHARD_VALUE="${NUM_SHARD:-${NPROC_PER_NODE_VALUE}}"
TOTAL_STEPS_VALUE="${TOTAL_STEPS:-200}"
SAVE_EVERY_VALUE="${SAVE_EVERY:-100}"
VALIDATION_STEPS_VALUE="${VALIDATION_STEPS:-8}"
LR_VALUE="${LR:-5e-6}"
NUM_WORKERS_VALUE="${NUM_WORKERS:-1}"
EXPECTED_TOKENS_VALUE="${EXPECTED_TOKENS:-6144}"
MAX_TOKENS_VALUE="${MAX_TOKENS:-12288}"
MAX_TOKENS_PER_SAMPLE_VALUE="${MAX_TOKENS_PER_SAMPLE:-6144}"
OPTIMIZER_VALUE="${OPTIMIZER:-adamw}"
GRADIENT_ACCUMULATION_STEPS_VALUE="${GRADIENT_ACCUMULATION_STEPS:-1}"
MAX_SAMPLES_PER_BATCH_VALUE="${MAX_SAMPLES_PER_BATCH:-1000000}"
SAVE_AT_END_VALUE="${SAVE_AT_END:-True}"
LOG_EVERY_VALUE="${LOG_EVERY:-10}"

torchrun \
  --nnodes="${NNODES_VALUE}" \
  --node_rank="${NODE_RANK_VALUE}" \
  --nproc_per_node="${NPROC_PER_NODE_VALUE}" \
  --master_addr="${MASTER_ADDR_VALUE}" \
  --master_port="${MASTER_PORT_VALUE}" \
  train/pretrain_unified_navit.py \
  --dataset_config_file data/configs/ada_frozenlake_toolcall_sft.yaml \
  --validation_dataset_config_file data/configs/ada_frozenlake_toolcall_validation.yaml \
  --validation_steps "${VALIDATION_STEPS_VALUE}" \
  --model_path "${BASE_MODEL_PATH}" \
  --resume_from "${BASE_MODEL_PATH}" \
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
  --lr "${LR_VALUE}" \
  --warmup_steps 10 \
  --lr_scheduler constant \
  --ce_weight 1 \
  --mse_weight 0 \
  --optimizer "${OPTIMIZER_VALUE}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS_VALUE}" \
  --total_steps "${TOTAL_STEPS_VALUE}" \
  --save_every "${SAVE_EVERY_VALUE}" \
  --save_at_end "${SAVE_AT_END_VALUE}" \
  --log_every "${LOG_EVERY_VALUE}" \
  --num_workers "${NUM_WORKERS_VALUE}" \
  --max_num_samples_per_batch "${MAX_SAMPLES_PER_BATCH_VALUE}" \
  --expected_num_tokens "${EXPECTED_TOKENS_VALUE}" \
  --max_num_tokens_per_sample "${MAX_TOKENS_PER_SAMPLE_VALUE}" \
  --max_num_tokens "${MAX_TOKENS_VALUE}" \
  --max_latent_size 64 \
  --num_shard "${NUM_SHARD_VALUE}" \
  --wandb_offline True \
  --wandb_name ada-frozenlake-toolcall-sft \
  --results_dir "${OUTPUT_ROOT}/logs" \
  --checkpoint_dir "${OUTPUT_ROOT}/checkpoints"
