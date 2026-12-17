#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'TXT'
usage: BASE_MODEL=DIR DATA_DIR=DIR OUTPUT_DIR=DIR scripts/train_sft.sh joint
       BASE_MODEL=DIR DATA_DIR=DIR OUTPUT_DIR=DIR scripts/train_sft.sh task [nothink|text_reasoning|tool|image_editing]

joint   MiHa-SFT: 64 trajectories per step, 5 epochs, constant learning rate 2e-5
task    one task, 3,000 steps of randomly filled 32,768-token packs, cosine learning rate 1e-5;
        a route name trains a single-route model, no name the multi-route model

BASE_MODEL  BAGEL-7B-MoT folder             DATA_DIR    output of prepare_data.py sft
OUTPUT_DIR  checkpoints and logs            NGPU        1, 2, 4 (default) or 8
optional: LR, STEPS, EPOCHS (joint), SAVE_EVERY, OPTIMIZER (adamw, adamw8bit, adafactor), DATA_SEED, PYTHON, MASTER_PORT
TXT
  exit 2
}

[[ $# -ge 1 && -n "${BASE_MODEL:-}" && -n "${DATA_DIR:-}" && -n "${OUTPUT_DIR:-}" ]] || usage
RECIPE="$1"
ROUTE="${2:-}"
NGPU="${NGPU:-4}"
PYTHON="${PYTHON:-python}"
OPTIMIZER="${OPTIMIZER:-adamw}"
[[ "${NGPU}" =~ ^(1|2|4|8)$ ]] || usage

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${OUTPUT_DIR}/logs" "${OUTPUT_DIR}/checkpoints"
BASE_MODEL="$(cd "${BASE_MODEL}" && pwd)"
DATA_DIR="$(cd "${DATA_DIR}" && pwd)"
OUTPUT_DIR="$(cd "${OUTPUT_DIR}" && pwd)"
[[ -f "${DATA_DIR}/parquet_info.json" && -f "${DATA_DIR}/rows.txt" ]] || { echo "${DATA_DIR} was not written by prepare_data.py sft" >&2; exit 2; }
[[ -f "${BASE_MODEL}/ema.safetensors" && -f "${BASE_MODEL}/ae.safetensors" ]] || { echo "${BASE_MODEL} lacks ema.safetensors or ae.safetensors" >&2; exit 2; }

ROWS="$(tr -d '[:space:]' < "${DATA_DIR}/rows.txt")"
CONFIG=miha_sft.yaml
[[ "${ROWS}" == *,0 ]] && CONFIG=miha_sft_no_switch.yaml

case "${RECIPE}" in
  joint)
    [[ -z "${ROUTE}" ]] || usage
    EPOCH_STEPS=$(( (${ROWS//,/+} + 63) / 64 ))
    STEPS="${STEPS:-$(( EPOCH_STEPS * ${EPOCHS:-5} ))}"
    SAVE_EVERY="${SAVE_EVERY:-${EPOCH_STEPS}}"
    RECIPE_ARGS=(
      --lr "${LR:-2e-5}" --lr_scheduler constant
      --four_mode_sampler stratified --pack_by_round True --pack_max_tokens 32768
      --gradient_accumulation_steps 4 --trajectories_per_device_step $(( 16 / NGPU ))
    )
    ;;
  task)
    case "${ROUTE}" in
      "") MODE="" ;;
      nothink) MODE=answer_only ;;
      text_reasoning) MODE=text_only ;;
      tool) MODE=tool_only ;;
      image_editing) MODE=generation_only ;;
      *) usage ;;
    esac
    STEPS="${STEPS:-3000}"
    SAVE_EVERY="${SAVE_EVERY:-${STEPS}}"
    ROUNDS=$(( NGPU < 4 ? 4 / NGPU : 1 ))
    PACK_TOKENS=$(( 131072 / (NGPU * ROUNDS) ))
    RECIPE_ARGS=(
      --lr "${LR:-1e-5}" --lr_scheduler cosine --min_lr 0
      --four_mode_sampler shuffle_pack --shuffle_pack_tokens "${PACK_TOKENS}" --pack_max_tokens "${PACK_TOKENS}"
      --gradient_accumulation_steps "${ROUNDS}" --trajectories_per_device_step 16
    )
    [[ -n "${MODE}" ]] && RECIPE_ARGS+=(--shuffle_pack_only_mode "${MODE}")
    ;;
  *) usage ;;
esac

export SFT_DATA_DIR="${DATA_DIR}"
export PYTHONPATH="${ROOT}/code/ThinkMorph${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export SHUFFLE_PACK_FRESH_DATA_ON_RESUME="${SHUFFLE_PACK_FRESH_DATA_ON_RESUME:-1}"
export SKIP_FINAL_OPTIMIZER_SAVE="${SKIP_FINAL_OPTIMIZER_SAVE:-1}"

echo "recipe=${RECIPE} route=${ROUTE:-all} rows=${ROWS} steps=${STEPS} save_every=${SAVE_EVERY} gpus=${NGPU}"
cd "${ROOT}/code/ThinkMorph"
exec "${PYTHON}" -m torch.distributed.run --nnodes=1 --nproc_per_node="${NGPU}" \
  --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-29781}" \
  train/pretrain_unified_navit.py \
  --dataset_config_file "data/configs/${CONFIG}" \
  --distributed_validation True --validation_steps 0 \
  --model_path "${BASE_MODEL}" --resume_from "${BASE_MODEL}" \
  --auto_resume True --resume_model_only True --finetune_from_hf True --finetune_from_ema True \
  --layer_module Qwen2MoTDecoderLayer --max_latent_size 64 \
  --visual_gen True --visual_und True --freeze_vit True --freeze_vae True \
  --text_cond_dropout_prob 0 --vit_cond_dropout_prob 0 --vae_cond_dropout_prob 0.3 \
  --enable_ema False --checkpoint_model_dtype bfloat16 \
  --optimizer "${OPTIMIZER}" --warmup_steps 10 --total_steps "${STEPS}" \
  --global_seed "${GLOBAL_SEED:-4396}" --data_seed "${DATA_SEED:-42}" \
  --ce_weight 1 --mse_weight 1 --ce_normalization token --ce_loss_reweighting False \
  --max_train_loss 1000 --max_unclipped_grad_norm 10000 \
  --four_mode_mixing True --four_mode_train_rows "${ROWS}" --four_mode_validation_rows "${ROWS}" \
  --four_mode_short_ramp 0 --pack_trajectories True \
  --max_num_samples_per_batch 1 --use_flex False \
  --expected_num_tokens 16384 --max_num_tokens_per_sample 16384 --max_num_tokens 16384 \
  --save_every "${SAVE_EVERY}" --save_at_end True --keep_epoch_weights True --async_model_saves "$([[ "${RECIPE}" == joint ]] && echo True || echo False)" \
  --checkpoint_eval_command "" --log_every 10 --num_workers 1 \
  --num_shard "${NGPU}" --backward_prefetch BACKWARD_PRE \
  --wandb_offline "${WANDB_OFFLINE:-True}" --wandb_name "$(basename "${OUTPUT_DIR}")" \
  --results_dir "${OUTPUT_DIR}/logs" --checkpoint_dir "${OUTPUT_DIR}/checkpoints" \
  "${RECIPE_ARGS[@]}"
