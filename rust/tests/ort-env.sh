#!/usr/bin/env bash
set -euo pipefail

script=$(dirname "$0")/../ort-env.sh
libs=$(mktemp -d /ws/.cache/i36-trt-test.XXXXXX)
trap 'rmdir "$libs" 2>/dev/null || { unlink "$libs/libnvinfer.so.10"; rmdir "$libs"; }' EXIT

if SEGGPT_TRT10_LIB_DIR="$libs" bash "$script" true; then
    echo "應拒絕缺少 libnvinfer.so.10 的目錄" >&2
    exit 1
fi

touch "$libs/libnvinfer.so.10"
SEGGPT_TRT10_LIB_DIR="$libs" bash "$script" bash -c '[[ "$LD_LIBRARY_PATH" == "$1:"* ]]' bash "$libs"
