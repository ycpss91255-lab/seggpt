#!/usr/bin/env bash
set -euo pipefail
script=$(dirname "$0")/../bench.sh
plan=$(bash "$script" --plan)
expected=$(cat <<'PLAN'
torch-fp32 torch-tf32 ort-py rust-cuda rust-cuda-tf32 rust-tensorrt
ort-py rust-cuda rust-cuda-tf32 rust-tensorrt torch-fp32 torch-tf32
rust-cuda-tf32 rust-tensorrt torch-fp32 torch-tf32 ort-py rust-cuda
PLAN
)
if [[ "$plan" != "$expected" ]]; then
    echo "三輪交錯順序不符" >&2
    diff -u <(printf '%s\n' "$expected") <(printf '%s\n' "$plan") >&2
    exit 1
fi
