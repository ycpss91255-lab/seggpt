#!/usr/bin/env bash
set -euo pipefail

checkout=$(pwd -P)
models=$(realpath -- "$1")
workspace=$(realpath -- "${SEGGPT_WORKSPACE:-$checkout}")
if [[ $models != "$workspace/"* || ( $checkout != "$workspace" && $checkout != "$workspace/"* ) ]]; then
    echo '請將 checkout 與模型放在 SEGGPT_WORKSPACE 內' >&2
    exit 2
fi
test -f "$models/instance_n2.onnx"
assets="/ws/$(realpath --relative-to="$workspace" "$checkout/test/assets")"
mkdir -p "$workspace/.cache"
run=$(mktemp -d "$workspace/.cache/i40-smoke.XXXXXXXX")
output="/ws/${run#"$workspace/"}"
mount=(--network none -v "$workspace:/ws")
tools=(docker run --rm "${mount[@]}" seggpt-i40-smoke:local)
"${tools[@]}" prepare "$assets" "$output"

nvidia-smi
utilization=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
if [[ $utilization != 0 ]]; then
    echo '請在 GPU 空閒時執行 hmbb 測試' >&2
    exit 1
fi
docker run --rm "${mount[@]}" --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro \
    seggpt-i40-runtime:local "/ws/${models#"$workspace/"}" "$output/hmbb_3.png" "$output/mask.png" \
    "$output/hmbb_1.png" "$output/hmbb_1_mask.png" "$output/hmbb_2.png" "$output/hmbb_2_mask.png"
"${tools[@]}" check "$assets" "$output"
