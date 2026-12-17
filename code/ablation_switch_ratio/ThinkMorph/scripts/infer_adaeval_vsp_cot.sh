#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THINKMORPH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_DIR="$(cd "${THINKMORPH_DIR}/../.." && pwd)"

PYTHON="${PYTHON:-/path/to/home/miniconda3/envs/thyme/bin/python}"
BASE_MODEL="${BASE_MODEL:-${WORKSPACE_DIR}/models/BAGEL-7B-MoT}"
CHECKPOINT="${CHECKPOINT:-${THINKMORPH_DIR}/../runs/ada_frozenlake_sft_8gpu/checkpoints/0000500}"
SYSTEM_PROMPT_SOURCE="${SYSTEM_PROMPT_SOURCE:-${THINKMORPH_DIR}/../data/unified/ada_frozenlake_sft/test/test-00000-of-00001.parquet}"
DATASET="${DATASET:-${THINKMORPH_DIR}/../data/raw/AdaEval-VSP}"
OUTPUT_DIR="${OUTPUT_DIR:-${THINKMORPH_DIR}/../runs/adaeval_vsp_cot}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
MAX_MEMORY_PER_GPU="${MAX_MEMORY_PER_GPU:-34GiB}"
MAX_SAMPLES="${MAX_SAMPLES:-}"
GPU_DEVICES_STRING="${GPU_DEVICES:-1 2 3 4 5 6 7}"
read -r -a GPU_DEVICES <<< "${GPU_DEVICES_STRING}"

if (( ${#GPU_DEVICES[@]} == 0 )); then
    echo "GPU_DEVICES must list at least one CUDA device" >&2
    exit 2
fi

mkdir -p "${OUTPUT_DIR}"
cd "${THINKMORPH_DIR}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Validate the local dataset once before loading model workers.
"${PYTHON}" infer_adaeval_vsp_cot.py --dataset "${DATASET}" --download-only

pids=()
cleanup() {
    for pid in "${pids[@]:-}"; do
        pkill -TERM -P "${pid}" 2>/dev/null || true
        kill "${pid}" 2>/dev/null || true
    done
}
trap cleanup INT TERM

num_shards=${#GPU_DEVICES[@]}
for ((shard = 0; shard < num_shards; shard++)); do
    extra=()
    if [[ -n "${MAX_SAMPLES}" ]]; then
        extra+=(--max-samples "${MAX_SAMPLES}")
    fi
    (
        set -o pipefail
        CUDA_VISIBLE_DEVICES="${GPU_DEVICES[shard]}" \
            "${PYTHON}" -u infer_adaeval_vsp_cot.py \
            --base-model-path "${BASE_MODEL}" \
            --checkpoint "${CHECKPOINT}" \
            --system-prompt-source "${SYSTEM_PROMPT_SOURCE}" \
            --dataset "${DATASET}" \
            --output "${OUTPUT_DIR}/part${shard}.jsonl" \
            --max-new-tokens "${MAX_NEW_TOKENS}" \
            --max-memory-per-gpu "${MAX_MEMORY_PER_GPU}" \
            --num-shards "${num_shards}" --shard-index "${shard}" \
            "${extra[@]}" \
            2>&1 | awk -v prefix="[worker ${shard}]" \
            '{ print prefix, $0; fflush() }' | tee "${OUTPUT_DIR}/part${shard}.log"
    ) &
    pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done
if (( status != 0 )); then
    echo "worker failed; inspect ${OUTPUT_DIR}/part*.log" >&2
    exit "${status}"
fi

"${PYTHON}" - "${OUTPUT_DIR}" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
rows = []
for path in sorted(root.glob("part*.jsonl")):
    rows.extend(json.loads(line) for line in path.open(encoding="utf-8"))
rows.sort(key=lambda row: row["global_index"])
with (root / "raw_outputs.jsonl").open("w", encoding="utf-8") as sink:
    for row in rows:
        sink.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"wrote {len(rows)} records to {root / 'raw_outputs.jsonl'}")
PY
