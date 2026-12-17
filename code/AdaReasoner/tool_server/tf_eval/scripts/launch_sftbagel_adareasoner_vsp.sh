#!/usr/bin/env bash
set -euo pipefail

ROOT=/path/to/home/mllm/unified_toolcall
ADA_ROOT="$ROOT/AdaReasoner"
PYTHON=/path/to/home/miniconda3/envs/thyme/bin/python
RUN_ROOT="${TF_EVAL_RUN_ROOT:-$ROOT/runs/ada_all_tasks_sft_best_vsp_eval}"
SAMPLE_COUNT="${TF_EVAL_MAX_SAMPLES:-1100}"
CONFIG_ROOT="$ADA_ROOT/tool_server/tf_eval/examples/configs"
ACTIVE_CONFIG_ROOT="$RUN_ROOT/configs"
DATASET="$ROOT/data/raw/adareasoner_eval/vsp"
MOLMO=/path/to/home/mllm/models/Molmo-7B-D-0924
CHECKPOINT_DIR="$(readlink -f "$ROOT/runs/ada_all_tasks_sft_8gpu/checkpoints/best")"
CHECKPOINT="$CHECKPOINT_DIR/model.safetensors"

mkdir -p "$RUN_ROOT" "$RUN_ROOT/logs" "$ACTIVE_CONFIG_ROOT" \
  "$RUN_ROOT/shard0" "$RUN_ROOT/shard1" "$RUN_ROOT/shard2"

for shard in 0 1 2; do
  sed -e "s|$ROOT/runs/adaeval_vsp_tool_eval|$RUN_ROOT|g" \
      -e "s|$ROOT/runs/ada_frozenlake_sft_8gpu/checkpoints/0000500|$CHECKPOINT_DIR|g" \
    "$CONFIG_ROOT/thinkmorph_bagel_vsp_local_shard${shard}.yaml" \
    >"$ACTIVE_CONFIG_ROOT/shard${shard}.yaml"
done

if [[ ! -f "$MOLMO/model.safetensors.index.json" ]]; then
  echo "Molmo model not found at $MOLMO" >&2
  exit 1
fi
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "BAGEL SFT checkpoint not found at $CHECKPOINT" >&2
  exit 1
fi
for split in verify_test navigation_test; do
  if [[ ! -f "$DATASET/${split}-00000-of-00001.parquet" ]]; then
    echo "AdaEval-VSP split not found: $split" >&2
    exit 1
  fi
done

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  for pid in "${EVAL_PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  if [[ -n "${PROGRESS_PID:-}" ]]; then kill "$PROGRESS_PID" 2>/dev/null || true; fi
  if [[ -n "${POINT_PID:-}" ]]; then kill "$POINT_PID" 2>/dev/null || true; fi
  if [[ -n "${CONTROLLER_PID:-}" ]]; then kill "$CONTROLLER_PID" 2>/dev/null || true; fi
  wait 2>/dev/null || true
  exit "$status"
}
trap cleanup EXIT INT TERM

cd "$ADA_ROOT"
"$PYTHON" -m tool_server.tool_workers.online_workers.controller \
  --host 0.0.0.0 --port 20001 \
  >"$RUN_ROOT/logs/controller.log" 2>&1 &
CONTROLLER_PID=$!

controller_ready=false
for _ in $(seq 1 60); do
  if "$PYTHON" - <<'PY' >/dev/null 2>&1
import requests
requests.post("http://localhost:20001/list_models", timeout=2).raise_for_status()
PY
  then controller_ready=true; break; fi
  sleep 1
done
if [[ "$controller_ready" != true ]] || ! kill -0 "$CONTROLLER_PID" 2>/dev/null; then
  echo "Controller failed; see $RUN_ROOT/logs/controller.log" >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
  -m tool_server.tool_workers.online_workers.molmo_point_worker \
  --host 0.0.0.0 --port 20027 \
  --controller_addr http://localhost:20001 \
  --worker_addr http://localhost:20027 \
  --model_name Point --model_path "$MOLMO" \
  --load_4bit true --max_concurrency 1 \
  >"$RUN_ROOT/logs/point.log" 2>&1 &
POINT_PID=$!

point_ready=false
for _ in $(seq 1 600); do
  if "$PYTHON" - <<'PY' >/dev/null 2>&1
import requests
models = requests.post("http://localhost:20001/list_models", timeout=2).json()["models"]
assert "Point" in models
status = requests.post(
    "http://localhost:20027/worker_get_status", json={}, timeout=2
)
status.raise_for_status()
assert "Point" in status.json()["model_names"]
PY
  then point_ready=true; break; fi
  if ! kill -0 "$POINT_PID" 2>/dev/null; then break; fi
  sleep 1
done
if [[ "$point_ready" != true ]]; then
  echo "Point worker failed; see $RUN_ROOT/logs/point.log" >&2
  exit 1
fi

export ADAEVAL_VSP_DATASET="$DATASET"
export TF_EVAL_MAX_SAMPLES="$SAMPLE_COUNT"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

EVAL_PIDS=()
for shard in 0 1 2; do
  case "$shard" in
    0) gpus=1,2 ;;
    1) gpus=3,4 ;;
    2) gpus=5,6 ;;
  esac
  CUDA_VISIBLE_DEVICES="$gpus" "$PYTHON" -m tool_server.tf_eval \
    --config "$ACTIVE_CONFIG_ROOT/shard${shard}.yaml" \
    >"$RUN_ROOT/logs/shard${shard}.log" 2>&1 &
  EVAL_PIDS+=("$!")
done

show_progress() {
  while true; do
    completed=0
    shard_counts=()
    for shard in 0 1 2; do
      checkpoint="$RUN_ROOT/shard${shard}/checkpoint.jsonl"
      count=0
      if [[ -f "$checkpoint" ]]; then count=$(wc -l <"$checkpoint"); fi
      shard_counts+=("$count")
      completed=$((completed + count))
    done
    printf '\rProgress: %d/%d (shard0=%s, shard1=%s, shard2=%s)' \
      "$completed" "$SAMPLE_COUNT" "${shard_counts[0]}" "${shard_counts[1]}" "${shard_counts[2]}"
    if [[ "$completed" -ge "$SAMPLE_COUNT" ]]; then printf '\n'; break; fi
    sleep 5
  done
}
show_progress &
PROGRESS_PID=$!

status=0
for pid in "${EVAL_PIDS[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
EVAL_PIDS=()
kill "$PROGRESS_PID" 2>/dev/null || true
wait "$PROGRESS_PID" 2>/dev/null || true
PROGRESS_PID=
if [[ "$status" -ne 0 ]]; then
  echo "At least one evaluator failed; inspect $RUN_ROOT/logs/shard*.log" >&2
  exit "$status"
fi

"$PYTHON" "$ADA_ROOT/tool_server/tf_eval/scripts/merge_score_vsp_shards.py" \
  --run-root "$RUN_ROOT" --expected-count "$SAMPLE_COUNT"
