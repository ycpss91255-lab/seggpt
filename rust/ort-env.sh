#!/usr/bin/env bash
set -euo pipefail

site=/opt/ort/lib/python3.11/site-packages
runtime="$site/onnxruntime/capi"
cuda_libs=$(find "$site/nvidia" -type d -name lib | sort | paste -sd :)
ORT_DYLIB_PATH=$(find "$runtime" -maxdepth 1 -type f -name 'libonnxruntime.so.*' -print -quit)
: "${ORT_DYLIB_PATH:?找不到 ONNX Runtime 動態函式庫}"
export ORT_DYLIB_PATH
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$runtime:$site/tensorrt_libs:$cuda_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$@"
