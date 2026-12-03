#!/usr/bin/env bash
set -euo pipefail
workspace=$(bash tools/deploy_quant/workspace.sh)
out="$workspace/output/i54"
mkdir -p "$out"
checkout="/ws/$(realpath --relative-to="$workspace" .)"
case "${1:-}" in
    "")
        models=/ws/output/onnx
        context=/ws/.cache/i54/epcontext
        prefix=seggpt
        log=epcontext
        ;;
    --official)
        models=/ws/output/i39/models
        context=/ws/.cache/i54/runtime-context
        prefix=instance
        log=official-epcontext
        ;;
    *) echo '使用方式：prebuild.sh [--official]' >&2; exit 2 ;;
esac
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools/rust_memory:tools/deploy_quant \
    python3 -c 'from baseline import check_gpu; print(check_gpu())' > "$out/$log-preflight.txt"
docker run --rm --network none --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro \
    -v "$workspace:/ws" -e NVIDIA_TF32_OVERRIDE=0 -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint bash seggpt-i54-toolchain:local -euc '
        site=/opt/ort/lib/python3.11/site-packages
        nvidia_libs=$(find "$site/nvidia" -type d -name lib | sort | paste -sd :)
        export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/ws/.cache/trt10/tensorrt_libs:$site/onnxruntime/capi:$nvidia_libs"
        /opt/ort/bin/python "$1" "$2" "$3" --model-prefix "$4"
    ' bash "$checkout/tools/rust_memory/prebuild.py" "$models" "$context" "$prefix" \
    2>&1 | tee "$out/$log-prebuild.log"
