#!/usr/bin/env bash
set -euo pipefail
workspace=$(bash tools/deploy_quant/workspace.sh)
out="$workspace/output/i54"
mkdir -p "$out"
checkout="/ws/$(realpath --relative-to="$workspace" .)"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools/rust_memory:tools/deploy_quant \
    python3 -c 'from baseline import check_gpu; print(check_gpu())' > "$out/epcontext-preflight.txt"
docker run --rm --network none --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro \
    -v "$workspace:/ws" -e NVIDIA_TF32_OVERRIDE=0 -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint bash seggpt-rust-spike:local -euc '
        site=/opt/ort/lib/python3.11/site-packages
        nvidia_libs=$(find "$site/nvidia" -type d -name lib | sort | paste -sd :)
        export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/ws/.cache/trt10/tensorrt_libs:$site/onnxruntime/capi:$nvidia_libs"
        /opt/ort/bin/python "$1" /ws/output/onnx /ws/.cache/i54/epcontext
    ' bash "$checkout/tools/rust_memory/prebuild.py" 2>&1 | tee "$out/epcontext-prebuild.log"
