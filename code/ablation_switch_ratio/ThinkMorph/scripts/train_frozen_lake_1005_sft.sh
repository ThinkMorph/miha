#!/usr/bin/env bash
# Validate the frozen release and reuse the established BAGEL SFT recipe.
# This entrypoint does not request compute resources; run it inside an approved
# 4-GPU training job. PREPARE_ONLY=1 checks readiness and prints the row contract.
set -euo pipefail
THINKMORPH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "${THINKMORPH_ROOT}/.." && pwd)"
FROZEN_LAKE_WORKSPACE="${FROZEN_LAKE_WORKSPACE:-/path/to/workspace/mllm}"
FROZEN_LAKE_DATA="${FROZEN_LAKE_DATA:-${PROJECT_ROOT}/data/unified/frozen_lake/frozen_lake_sft_1024_tool_plan}"
PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/conda_envs/bagel/bin/python}"
mapfile -t FROZEN_LAKE_COUNTS < <("${PYTHON_BIN}" -B - "${FROZEN_LAKE_DATA}" "${FROZEN_LAKE_WORKSPACE}" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
root, workspace = map(Path, sys.argv[1:])
def file_sha256(path):
 digest = hashlib.sha256()
 with path.open('rb') as stream:
  for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
   digest.update(chunk)
 return digest.hexdigest()
release = json.loads((root / 'summary.json').read_text())
assert release['status'] == 'ready_for_training', 'Release has not passed final independent/manual review'
assert release['questions'] == 3000 and release['trajectories'] == 12616
validation = release['validation']
assert validation['hard_checks_pass'] and validation['error_count'] == 0
assert validation['unresolved_semantic_candidates'] == 0
assert release['manual_review']['status'] == 'pass'
assert release['training_preflight']['status'] == 'pass'
report = json.loads((root / 'training_preflight.json').read_text())
assert report['status'] == 'pass' and report['all_physical_rows_compiled_and_packed'] and report['no_skipping']
assert report['frozen_inputs_unchanged']
assert report['context_only_rows_checked'] == report['context_dropout_one_rows_checked'] == 150
graph = report['implementation_tests']['actual_single_route_distributed_loss']
assert graph['ranks'] == 4
assert all(graph[field] for field in ('empty_ce_and_mse_graph_connected','inactive_loss_zero',
 'fully_inactive_round_leaves_gradients_unchanged','all_parameter_gradients_connected',
 'actual_forward_moe_understanding_and_generation_routing_exercised',
 'losses_gradients_parameters_finite','collective_completed'))
for name, expected in report['runtime_input_sha256'].items():
 assert file_sha256(Path(name)) == expected, 'Runtime input changed since preflight: '+name
assert report['coverage']['questions'] == 3000 and report['coverage']['regular_routes_complete']
assert report['coverage']['verify_tool_and_editing_complete']
assert report['token_limit'] == 16384 and report['world_size'] == 4
assert report['model_flow_mse_target_mask_agrees_for_all_rows']
assert report['trajectories_per_device_step'] == 2 and report['train_accumulation'] == 2
for name, expected in report['parquet_sha256'].items():
 assert file_sha256(root / name) == expected, 'Data changed since preflight: '+name
 assert release['parquet_files'][name]['sha256'] == expected, 'Release summary points at different Parquet: '+name
for name, expected in report['code_sha256'].items():
 assert file_sha256(workspace / name) == expected, 'Code changed since preflight: '+name
modes = ('answer_only','text_only','tool_only','generation_only','tool_generation_switch')
for mode in modes:
 for split in ('train','validation'):
  single = report['single_route_loader_epochs'][mode+'/'+split]
  assert not single['missing_rows'] and not single['duplicate_rows'] and not single['skipped_rows']
  assert single['mid_epoch_restart_rank_checks'] == single['boundary_restart_rank_checks'] == 4
  assert single['executable_training_support'] == 'single_route_exact_epoch opt-in'
  assert single['actual_dataloader_and_trainer_collate']
for split in ('train','validation'):
 audit = report['mixed_epochs'][split]
 assert audit['epochs'] >= 1 and not audit['duplicate_rows'] and not audit['missing_rows'] and not audit['skipped_rows']
 assert audit['trainer_round_quotas_match'] and audit['restart_rank_checks'] == audit['mid_epoch_restart_rank_checks'] == 4
 assert audit['actual_dataloader_and_trainer_collate']
 print(','.join(str(audit['counts'][mode]) for mode in modes))
PY
)
if [[ "${#FROZEN_LAKE_COUNTS[@]}" != 2 ]]; then
  echo 'Frozen Lake 1005 readiness verification failed.' >&2
  exit 2
fi
export FOUR_MODE_TRAIN_ROWS="${FROZEN_LAKE_COUNTS[0]}"
export FOUR_MODE_VALIDATION_ROWS="${FROZEN_LAKE_COUNTS[1]}"
FROZEN_LAKE_ROUTE="${FROZEN_LAKE_ROUTE:-four_mode_switch}"
case "${FROZEN_LAKE_ROUTE}" in
  four_mode_switch) export ROUTE=fl1005_four_mode_switch ;;
  answer_only|text_only|tool_only|generation_only|tool_generation_switch)
    export ROUTE="fl1005_${FROZEN_LAKE_ROUTE}"
    IFS=',' read -r -a FROZEN_LAKE_TRAIN_POOL_ROWS <<< "${FOUR_MODE_TRAIN_ROWS}"
    IFS=',' read -r -a FROZEN_LAKE_VALIDATION_POOL_ROWS <<< "${FOUR_MODE_VALIDATION_ROWS}"
    FROZEN_LAKE_MODES=(answer_only text_only tool_only generation_only tool_generation_switch)
    for index in "${!FROZEN_LAKE_MODES[@]}"; do
      if [[ "${FROZEN_LAKE_MODES[index]}" == "${FROZEN_LAKE_ROUTE}" ]]; then
        export FROZEN_LAKE_SINGLE_TRAIN_ROWS="${FROZEN_LAKE_TRAIN_POOL_ROWS[index]}"
        export FROZEN_LAKE_SINGLE_VALIDATION_ROWS="${FROZEN_LAKE_VALIDATION_POOL_ROWS[index]}"
      fi
    done
    ;;
  *) echo "Unknown Frozen Lake 1005 route: ${FROZEN_LAKE_ROUTE}" >&2; exit 2 ;;
esac
export NUM_GPUS=4 NPROC_PER_NODE=4 NUM_SHARD=4
export TRAJECTORIES_PER_DEVICE_STEP=2 GRADIENT_ACCUMULATION_STEPS=2
export MAX_NUM_TOKENS=16384 FOUR_MODE_SHORT_RAMP=0
export TEXT_COND_DROPOUT=0 VIT_COND_DROPOUT=0 VAE_COND_DROPOUT=0
export DATA_SEED=20261005 NUM_WORKERS=0 CE_WEIGHT=1 MSE_WEIGHT=1 CE_LOSS_REWEIGHTING=False
export AUTO_RESUME=False FINAL_EVAL_COMMAND=off
export WANDB_NAME="${WANDB_NAME:-frozen-lake-1005-${FROZEN_LAKE_ROUTE}-sft}"
for split in train validation; do
  for mode in answer_only text_only tool_only generation_only tool_generation_switch; do
    prefix="FROZEN_LAKE_1005_FOUR_MODE_SWITCH_${mode^^}_${split^^}"
    export "${prefix}_DIR=${FROZEN_LAKE_DATA}/four_mode_switch/${split}/${mode}"
    export "${prefix}_PARQUET_INFO=${FROZEN_LAKE_DATA}/four_mode_switch/parquet_info/${mode}_${split}.json"
    single_prefix="FROZEN_LAKE_1005_${mode^^}_${split^^}"
    export "${single_prefix}_DIR=${FROZEN_LAKE_DATA}/${mode}/${split}"
    export "${single_prefix}_PARQUET_INFO=${FROZEN_LAKE_DATA}/parquet_info/${mode}_${split}.json"
  done
done
printf 'Frozen Lake 1005 ready: train=%s validation=%s; 4 ranks x 2 slots x 2 accumulation; context image MSE=0.\n' "${FOUR_MODE_TRAIN_ROWS}" "${FOUR_MODE_VALIDATION_ROWS}"
printf 'Selected route=%s; inactive tail slots carry no physical row and zero CE/MSE.\n' "${FROZEN_LAKE_ROUTE}"
if [[ "${PREPARE_ONLY:-0}" == 1 ]]; then
  exit 0
fi
: "${BASE_MODEL_PATH:?Set the BAGEL released EMA model directory}"
: "${OUTPUT_ROOT:?Set a fresh unused training output directory}"
if [[ -e "${OUTPUT_ROOT}" ]]; then
  echo "Fresh Frozen Lake 1005 training requires an unused OUTPUT_ROOT: ${OUTPUT_ROOT}" >&2
  exit 2
fi
export BASE_MODEL_PATH OUTPUT_ROOT PYTHON_BIN
exec bash "${THINKMORPH_ROOT}/scripts/train_visual_search_0917_sft.sh"
