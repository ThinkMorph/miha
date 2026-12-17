#!/usr/bin/env bash
set -euo pipefail

: "${BASE_MODEL_PATH:?Set BASE_MODEL_PATH to the BAGEL/ThinkMorph base checkpoint directory}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT for logs and checkpoints}"

THINKMORPH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "${THINKMORPH_ROOT}/.." && pwd)"
cd "${THINKMORPH_ROOT}"
export PYTHONPATH="${THINKMORPH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export ADA_TC_TRAIN_DIR="${PROJECT_ROOT}/data/unified/ada_tc_sft/train_distributed_8gpu"
export ADA_TC_PARQUET_INFO="${PROJECT_ROOT}/data/unified/ada_tc_sft/parquet_info/ada_tc_train_distributed_8gpu.json"
export ADA_TC_VALIDATION_DIR="${PROJECT_ROOT}/data/unified/ada_tc_sft/test"
export ADA_TC_VALIDATION_PARQUET_INFO="${PROJECT_ROOT}/data/unified/ada_tc_sft/parquet_info/ada_tc_validation.json"

# 2025 source rows are padded like DistributedSampler to 2032 rows: 254 rows
# per GPU per epoch. Three epochs with accumulation=2 are 254*3/2=381 updates.
torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --nproc_per_node=8 \
  --master_addr=127.0.0.1 \
  --master_port="${MASTER_PORT:-29610}" \
  train/pretrain_unified_navit.py \
  --dataset_config_file data/configs/ada_tc_toolcall_sft.yaml \
  --validation_dataset_config_file data/configs/ada_tc_toolcall_validation.yaml \
  --validation_steps 225 \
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
  --lr 1e-5 \
  --warmup_steps 10 \
  --lr_scheduler constant \
  --ce_weight 1 \
  --mse_weight 0 \
  --gradient_accumulation_steps 2 \
  --total_steps 381 \
  --save_every 127 \
  --log_every 10 \
  --num_workers 1 \
  --max_num_samples_per_batch 1 \
  --expected_num_tokens 6144 \
  --max_num_tokens_per_sample 6144 \
  --max_num_tokens 12288 \
  --max_latent_size 64 \
  --num_shard 8 \
  --wandb_offline True \
  --wandb_name ada-tc-toolcall-sft \
  --results_dir "${OUTPUT_ROOT}/logs" \
  --checkpoint_dir "${OUTPUT_ROOT}/checkpoints"