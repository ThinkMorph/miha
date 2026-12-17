#!/usr/bin/env bash
set -euo pipefail

A="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
C="$(dirname "${A}")"
[[ $# -ge 2 ]] || { echo "usage: [SEGMENT_ATTENTION=0] run_4gpu.sh <fl|vs|jigsaw> <r0|half|native|r088|r040> [steps]" >&2; exit 2; }
export TASK="$1" VARIANT="$2" NGPU=4
[[ $# -ge 3 ]] && export STEPS="$3"
export PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/conda_envs/bagel/bin/python}"
export DATA_UNIFIED="${DATA_UNIFIED:-${C}/data/unified}"
export BASE_MODEL="${BASE_MODEL:-/path/to/workspace/models/BAGEL-7B-MoT}"
export RUNS_ROOT="${RUNS_ROOT:-${C}/runs/switch_ratio}"
export HF_HOME="${HF_HOME:-/path/to/workspace/mllm/hf_cache}"
mkdir -p "${RUNS_ROOT}"
exec bash "${A}/train_ablation.sh"
