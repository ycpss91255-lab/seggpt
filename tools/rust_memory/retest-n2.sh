#!/usr/bin/env bash
set -euo pipefail
workspace=$(bash tools/deploy_quant/workspace.sh)
out="$workspace/output/i54/retest-n2"
mkdir -p "$out"
for round in 0 1 2; do
    if (( round % 2 )); then order=(trim baseline); else order=(baseline trim); fi
    for memory in "${order[@]}"; do
        dir="$out/$round/$memory"
        mkdir -p "$dir"
        PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools/rust_memory:tools/deploy_quant \
            python3 -c 'from baseline import check_gpu; print(check_gpu())' > "$dir/preflight.txt"
        docker run --rm --network none --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro \
            -v "$workspace:/ws" -e "SEGGPT_MEMORY_EXPERIMENT=$memory" \
            --entrypoint /ws/output/i54/bin/seggpt_rs seggpt-i44-rust:local \
            --ep cuda --n 2 --output "/ws/output/i54/retest-n2/$round/$memory" \
            > "$dir/run.log" 2>&1
    done
done
