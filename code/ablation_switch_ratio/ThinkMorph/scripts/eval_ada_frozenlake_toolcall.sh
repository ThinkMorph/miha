#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THINKMORPH_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_DIR="$(cd "${THINKMORPH_DIR}/../.." && pwd)"

PYTHON="${PYTHON:-/path/to/home/miniconda3/envs/thyme/bin/python}"
BASE_MODEL="${BASE_MODEL:-${WORKSPACE_DIR}/models/BAGEL-7B-MoT}"
CHECKPOINT="${CHECKPOINT:-${THINKMORPH_DIR}/../runs/ada_frozenlake_sft_8gpu/checkpoints/0000500}"
TEST_PARQUET="${TEST_PARQUET:-${THINKMORPH_DIR}/../data/unified/ada_frozenlake_sft/test/test-00000-of-00001.parquet}"
OUTPUT_DIR="${OUTPUT_DIR:-${THINKMORPH_DIR}/../runs/ada_frozenlake_sft_8gpu/eval}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
MAX_MEMORY_PER_GPU="${MAX_MEMORY_PER_GPU:-34GiB}"

mkdir -p "${OUTPUT_DIR}"
cd "${THINKMORPH_DIR}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

pids=()
for shard in 0 1 2 3; do
    first_gpu=$((shard * 2))
    second_gpu=$((first_gpu + 1))
    CUDA_VISIBLE_DEVICES="${first_gpu},${second_gpu}" \
        "${PYTHON}" eval_ada_toolcall.py \
        --base-model-path "${BASE_MODEL}" \
        --checkpoint "${CHECKPOINT}" \
        --test-parquet "${TEST_PARQUET}" \
        --output "${OUTPUT_DIR}/sft-0000500-part${shard}.jsonl" \
        --max-new-tokens "${MAX_NEW_TOKENS}" \
        --max-memory-per-gpu "${MAX_MEMORY_PER_GPU}" \
        --num-shards 4 \
        --shard-index "${shard}" \
        >"${OUTPUT_DIR}/sft-0000500-part${shard}.log" 2>&1 &
    pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
    wait "${pid}" || status=1
done
exit "${status}"