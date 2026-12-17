#!/usr/bin/env bash
set -euo pipefail

: "${BASE_MODEL_PATH:?Set BASE_MODEL_PATH to the BAGEL-7B-MoT base checkpoint directory}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT for logs and checkpoints}"

THINKMORPH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "${THINKMORPH_ROOT}/.." && pwd)"
cd "${THINKMORPH_ROOT}"
export PYTHONPATH="${THINKMORPH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOOL_GEN_FROZENLAKE_TRAIN_DIR="${PROJECT_ROOT}/data/unified/tool_gen_frozenlake_sft/train"
export TOOL_GEN_FROZENLAKE_TRAIN_PARQUET_INFO="${PROJECT_ROOT}/data/unified/tool_gen_frozenlake_sft/parquet_info/tool_gen_frozenlake_train.json"
export TOOL_GEN_FROZENLAKE_VALIDATION_DIR="${PROJECT_ROOT}/data/unified/tool_gen_frozenlake_sft/validation"
export TOOL_GEN_FROZENLAKE_VALIDATION_PARQUET_INFO="${PROJECT_ROOT}/data/unified/tool_gen_frozenlake_sft/parquet_info/tool_gen_frozenlake_validation.json"

# 11,475 rows / (GPUs * 2 accumulation), rounded up, per nominal epoch.
# Qwen2MoTDecoderLayer routes text/ViT tokens through understanding experts and
# generated-image VAE tokens through generation experts in the same forward.
# Stability smoke example: TOTAL_STEPS=30 SAVE_EVERY=100000 SAVE_AT_END=False
# VALIDATION_STEPS=0 LOG_EVERY=1. This deliberately writes no checkpoint.
NUM_GPUS="${NUM_GPUS:-8}"
EPOCH_STEPS=$(( (11475 + NUM_GPUS * 2 - 1) / (NUM_GPUS * 2) ))
TOTAL_STEPS="${TOTAL_STEPS:-$(( EPOCH_STEPS * 3 ))}"
SAVE_EVERY="${SAVE_EVERY:-${EPOCH_STEPS}}"
VALIDATION_STEPS="${VALIDATION_STEPS:-160}"
OPTIMIZER="${OPTIMIZER:-adafactor}"
TEXT_COND_DROPOUT="${TEXT_COND_DROPOUT:-0}"
VIT_COND_DROPOUT="${VIT_COND_DROPOUT:-0}"
VAE_COND_DROPOUT="${VAE_COND_DROPOUT:-0.3}"
EXPECTED_TOKENS="${EXPECTED_TOKENS:-4096}"
MAX_TOKENS_PER_SAMPLE="${MAX_TOKENS_PER_SAMPLE:-4096}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
USE_FLEX="${USE_FLEX:-False}"
PYTHON_BIN="${PYTHON_BIN:-python}"
"${PYTHON_BIN}" -m torch.distributed.run \
  --nnodes=1 \
  --node_rank=0 \
  --nproc_per_node="${NUM_GPUS}" \
  --master_addr=127.0.0.1 \
  --master_port="${MASTER_PORT:-29620}" \
  train/pretrain_unified_navit.py \
  --dataset_config_file data/configs/tool_gen_frozenlake_sft.yaml \
  --validation_dataset_config_file data/configs/tool_gen_frozenlake_validation.yaml \
  --distributed_validation True \
  --validation_steps "${VALIDATION_STEPS}" \
  --model_path "${BASE_MODEL_PATH}" \
  --resume_from "${BASE_MODEL_PATH}" \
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
  --optimizer "${OPTIMIZER}" \
  --lr 1e-5 \
  --warmup_steps 10 \
  --lr_scheduler constant \
  --ce_weight 1 \
  --mse_weight 1 \
  --max_train_loss "${MAX_TRAIN_LOSS:-1000}" \
  --max_unclipped_grad_norm "${MAX_UNCLIPPED_GRAD_NORM:-10000}" \
  --gradient_accumulation_steps 2 \
  --total_steps "${TOTAL_STEPS}" \
  --save_every "${SAVE_EVERY}" \
  --save_at_end "${SAVE_AT_END:-True}" \
  --log_every "${LOG_EVERY:-10}" \
  --num_workers 1 \
  --max_num_samples_per_batch 1 \
  --expected_num_tokens "${EXPECTED_TOKENS}" \
  --max_num_tokens_per_sample "${MAX_TOKENS_PER_SAMPLE}" \
  --max_num_tokens "${MAX_TOKENS}" \
  --use_flex "${USE_FLEX}" \
  --max_latent_size 64 \
  --num_shard "${NUM_GPUS}" \
  --wandb_offline True \
  --wandb_name tool-gen-frozenlake-sft \
  --results_dir "${OUTPUT_ROOT}/logs" \
  --checkpoint_dir "${OUTPUT_ROOT}/checkpoints"