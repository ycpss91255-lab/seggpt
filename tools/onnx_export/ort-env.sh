#!/usr/bin/env bash
set -euo pipefail
site=/opt/ort/lib/python3.11/site-packages
nvidia_libs=$(find "$site/nvidia" -type d -name lib | sort | paste -sd :)
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$site/onnxruntime/capi:$site/tensorrt_libs:$nvidia_libs"
exec /opt/ort/bin/python "$@"
