#!/usr/bin/env bash
# Joint four-task SFT (Frozen Lake, Visual Search, Depth, Jigsaw ViT 224) from BAGEL-7B-MoT on
# data/unified/joint_sft_1026. User decisions 2026-10-25/26:
#   75% of each task's questions (25% held out for RL), passes per task x route of plan v3, five route pools mixed in
#   every step; 64 trajectories per step = 4 GPUs x 4 trajectories per forward x 4 accumulation rounds (FSDP
#   reduce-scatters at every backward, so the update equals one reduce after 4 rounds); lr 2e-5 constant (warmup 10);
#   CE_NORMALIZATION=token_answer_span; MAX_NUM_TOKENS=16384; no validation; checkpoints at the 5 epoch boundaries:
#   weights only, written in the background (--async_model_saves), except the end of the run (full state).
# 2026-11-15 (user): EQUAL_ROUTES=True (default) gives every step 16 trajectories from each of the four routes
#   (switch counts as tool); the tasks within a route are drawn from the shuffled pools. EQUAL_ROUTES=False
#   restores the joint_1026 quotas, proportional to the pools' rows.
# Everything else as the single-task unified runs (train_visual_search_0917_sft.sh): adafactor, VAE cond dropout 0.3,
# cfg on, data seed 42, one loader worker, bf16 checkpoints, no EMA, packed trajectories (32,768 tokens per forward).
#
# Required: OUTPUT_ROOT, BASE_MODEL_PATH, PYTHON_BIN, JOINT_ROOT (the view), TOTAL_STEPS (where this invocation
# stops; the full budget is the view's rows / 64), SAVE_STEPS (the epoch boundaries). Optional: LR (2e-5),
# PACK_CHECK=True (compare the packed and independent paths on the first step and exit; the check supports only
# CE_NORMALIZATION=token, which the runner passes for it: the per-round grouping does not depend on the objective), MASTER_PORT.
set -euo pipefail
: "${OUTPUT_ROOT:?}" "${BASE_MODEL_PATH:?}" "${PYTHON_BIN:?}" "${JOINT_ROOT:?}" "${TOTAL_STEPS:?}" "${SAVE_STEPS:?}"

THINKMORPH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${THINKMORPH_ROOT}"
export PYTHONPATH="${THINKMORPH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

for mode in answer_only text_only tool_only generation_only tool_generation_switch; do
  export "JOINT_1026_${mode^^}_TRAIN_DIR=${JOINT_ROOT}/four_mode_switch/train/${mode}"
  export "JOINT_1026_${mode^^}_TRAIN_PARQUET_INFO=${JOINT_ROOT}/four_mode_switch/parquet_info/${mode}_train.json"
done
ROWS="$(cat "${JOINT_ROOT}/COMPLETE.txt")"
[[ "${ROWS}" =~ ^[1-9][0-9]*(,[1-9][0-9]*){4}$ ]] || { echo "bad COMPLETE.txt rows '${ROWS}'" >&2; exit 2; }
TOTAL_ROWS=$(( ${ROWS//,/+} ))
(( TOTAL_ROWS % 64 == 0 )) || { echo "view rows ${TOTAL_ROWS} not a multiple of 64" >&2; exit 2; }
BUDGET_STEPS=$(( TOTAL_ROWS / 64 ))
EPOCH_STEPS=$(( (BUDGET_STEPS + 4) / 5 ))
(( TOTAL_STEPS >= 1 && TOTAL_STEPS <= BUDGET_STEPS )) || { echo "TOTAL_STEPS ${TOTAL_STEPS} outside 1..${BUDGET_STEPS}" >&2; exit 2; }
LR="${LR:-2e-5}"
mkdir -p "${OUTPUT_ROOT}/logs" "${OUTPUT_ROOT}/checkpoints"
echo "joint_root=${JOINT_ROOT} rows=${ROWS} budget_steps=${BUDGET_STEPS} total_steps=${TOTAL_STEPS} save_steps=${SAVE_STEPS} lr=${LR}"
echo "started_at=$(date --iso-8601=seconds) job=${SLURM_JOB_ID:-} node=${SLURMD_NODENAME:-}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

"${PYTHON_BIN}" -m torch.distributed.run --nnodes=1 --node_rank=0 --nproc_per_node=4 \
  --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-29781}" \
  train/pretrain_unified_navit.py \
  --dataset_config_file data/configs/joint_1026_four_mode_switch_sft.yaml \
  --distributed_validation True \
  --validation_steps 0 \
  --model_path "${BASE_MODEL_PATH}" \
  --resume_from "${BASE_MODEL_PATH}" \
  --auto_resume True \
  --resume_model_only True \
  --finetune_from_hf True \
  --finetune_from_ema True \
  --layer_module Qwen2MoTDecoderLayer \
  --visual_gen True --visual_und True --freeze_vit True --freeze_vae True \
  --text_cond_dropout_prob 0 --vit_cond_dropout_prob 0 --vae_cond_dropout_prob 0.3 \
  --enable_ema False --checkpoint_model_dtype bfloat16 \
  --optimizer adafactor --global_seed 4396 --data_seed 42 \
  --lr "${LR}" --warmup_steps 10 --lr_scheduler constant \
  --ce_weight 1 --mse_weight 1 \
  --four_mode_mixing True --four_mode_train_rows "${ROWS}" --four_mode_validation_rows 4,4,4,4,1 \
  --four_mode_short_ramp 0 --four_mode_equal_routes "${EQUAL_ROUTES:-True}" \
  --ce_loss_reweighting False --max_train_loss 1000 --max_unclipped_grad_norm 10000 \
  --gradient_accumulation_steps 4 --trajectories_per_device_step 4 \
  --total_steps "${TOTAL_STEPS}" --save_every "${EPOCH_STEPS}" --save_steps "${SAVE_STEPS}" --save_at_end True \
  --keep_epoch_weights True --async_model_saves True \
  --checkpoint_eval_command "" --log_every "${LOG_EVERY:-10}" --num_workers 1 \
  --max_num_samples_per_batch 1 --expected_num_tokens 16384 --max_num_tokens_per_sample 16384 --max_num_tokens 16384 \
  --use_flex False --pack_trajectories True --pack_by_round True --pack_max_tokens 32768 \
  --pack_check "${PACK_CHECK:-False}" --ce_normalization "${CE_NORMALIZATION:-token_answer_span}" \
  --max_latent_size 64 --num_shard 4 --backward_prefetch BACKWARD_PRE \
  --wandb_offline True --wandb_name "${WANDB_NAME:-joint-1026-four-task-sft}" \
  --results_dir "${OUTPUT_ROOT}/logs" --checkpoint_dir "${OUTPUT_ROOT}/checkpoints"

[[ "${PACK_CHECK:-False}" == True ]] && exit 0
"${PYTHON_BIN}" - "${OUTPUT_ROOT}" "${TOTAL_STEPS}" "${BUDGET_STEPS}" <<'PY'
import datetime, json, os, sys
from pathlib import Path
root, total, budget = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
state = json.loads((root / "checkpoints" / "checkpoint_state.json").read_text())
name = "training_complete.json" if total == budget else f"stopped_at_{total:07d}.json"
record = dict(finished_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
              slurm_job_id=os.environ.get("SLURM_JOB_ID"), total_steps=total, budget_steps=budget,
              checkpoint_state=state)
tmp = root / f".{name}.tmp"
tmp.write_text(json.dumps(record, indent=2) + "\n")
os.replace(tmp, root / name)
print(f"{name} last_step={state.get('last_step')}")
PY
