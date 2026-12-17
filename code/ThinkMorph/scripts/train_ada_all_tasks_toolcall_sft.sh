#!/usr/bin/env bash
set -euo pipefail

: "${BASE_MODEL_PATH:?Set BASE_MODEL_PATH to the BAGEL/ThinkMorph base checkpoint directory}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT for logs and checkpoints}"

THINKMORPH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "${THINKMORPH_ROOT}/.." && pwd)"
cd "${THINKMORPH_ROOT}"
export PYTHONPATH="${THINKMORPH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

export ADA_FROZENLAKE_TRAIN_DIR="${PROJECT_ROOT}/data/unified/ada_frozenlake_sft/train"
export ADA_FROZENLAKE_PARQUET_INFO="${PROJECT_ROOT}/data/unified/ada_frozenlake_sft/parquet_info/ada_frozenlake_train.json"
export ADA_FROZENLAKE_VALIDATION_DIR="${PROJECT_ROOT}/data/unified/ada_frozenlake_sft/test"
export ADA_FROZENLAKE_VALIDATION_PARQUET_INFO="${PROJECT_ROOT}/data/unified/ada_frozenlake_sft/parquet_info/ada_frozenlake_validation.json"
export ADA_JIGSAW_TRAIN_DIR="${PROJECT_ROOT}/data/unified/ada_jigsaw_sft/train"
export ADA_JIGSAW_PARQUET_INFO="${PROJECT_ROOT}/data/unified/ada_jigsaw_sft/parquet_info/ada_jigsaw_train.json"
export ADA_JIGSAW_VALIDATION_DIR="${PROJECT_ROOT}/data/unified/ada_jigsaw_sft/test"
export ADA_JIGSAW_VALIDATION_PARQUET_INFO="${PROJECT_ROOT}/data/unified/ada_jigsaw_sft/parquet_info/ada_jigsaw_validation.json"
export ADA_WEBQA_TRAIN_DIR="${PROJECT_ROOT}/data/unified/ada_webqa_sft/train"
export ADA_WEBQA_PARQUET_INFO="${PROJECT_ROOT}/data/unified/ada_webqa_sft/parquet_info/ada_webqa_train.json"
export ADA_WEBQA_VALIDATION_DIR="${PROJECT_ROOT}/data/unified/ada_webqa_sft/test"
export ADA_WEBQA_VALIDATION_PARQUET_INFO="${PROJECT_ROOT}/data/unified/ada_webqa_sft/parquet_info/ada_webqa_validation.json"

torchrun \
  --nnodes="${NNODES:-1}" \
  --node_rank="${NODE_RANK:-0}" \
  --nproc_per_node="${NPROC_PER_NODE:-8}" \
  --master_addr="${MASTER_ADDR:-127.0.0.1}" \
  --master_port="${MASTER_PORT:-29600}" \
  train/pretrain_unified_navit.py \
  --dataset_config_file data/configs/ada_all_tasks_toolcall_sft.yaml \
  --validation_dataset_config_file data/configs/ada_all_tasks_toolcall_validation.yaml \
  --validation_steps "${VALIDATION_STEPS:-16}" \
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
  --lr "${LR:-5e-6}" \
  --warmup_steps "${WARMUP_STEPS:-10}" \
  --lr_scheduler constant \
  --ce_weight 1 \
  --mse_weight 0 \
  --total_steps "${TOTAL_STEPS:-500}" \
  --save_every "${SAVE_EVERY:-100}" \
  --log_every 10 \
  --num_workers "${NUM_WORKERS:-1}" \
  --expected_num_tokens "${EXPECTED_TOKENS:-6144}" \
  --max_num_tokens_per_sample "${MAX_TOKENS_PER_SAMPLE:-6144}" \
  --max_num_tokens "${MAX_TOKENS:-12288}" \
  --max_latent_size 64 \
  --num_shard "${NUM_SHARD:-8}" \
  --wandb_offline True \
  --wandb_name ada-all-tasks-toolcall-sft \
  --results_dir "${OUTPUT_ROOT}/logs" \
  --checkpoint_dir "${OUTPUT_ROOT}/checkpoints"