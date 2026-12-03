#!/usr/bin/env bash
set -euo pipefail
workspace=$(bash tools/deploy_quant/workspace.sh)
out="$workspace/output/i54/retest-trt-n2"
mkdir -p "$out"
for round in 0 1 2; do
    if (( round % 2 )); then order=(context cache); else order=(cache context); fi
    for mode in "${order[@]}"; do
        model_dir=/ws/output/onnx
        if [[ "$mode" == context ]]; then model_dir=/ws/.cache/i54/epcontext; fi
        dir="$out/$round/$mode"
        mkdir -p "$dir"
        PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools/rust_memory:tools/deploy_quant \
            python3 -c 'from baseline import check_gpu; print(check_gpu())' > "$dir/preflight.txt"
        docker run --rm --network none --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro \
            -v "$workspace:/ws" -e SEGGPT_MEMORY_EXPERIMENT=baseline \
            --entrypoint /ws/output/i54/bin/seggpt_rs seggpt-i54-no-builder-resource:local \
            --ep tensorrt --n 2 --model-dir "$model_dir" --engine-cache /ws/.cache/i54/epcontext/engines \
            --output "/ws/output/i54/retest-trt-n2/$round/$mode" > "$dir/run.log" 2>&1
    done
done
