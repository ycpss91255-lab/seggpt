#!/usr/bin/env bash
set -euo pipefail
workspace=$(bash tools/deploy_quant/workspace.sh)
out="$workspace/output/i54"
mkdir -p "$out"
docker build -f tools/rust_memory/docker/Strace.Dockerfile -t seggpt-i54-strace:local tools/rust_memory/docker \
    > "$out/strace-build.log" 2>&1
for variant in baseline external-direct; do
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools/rust_memory:tools/deploy_quant \
        python3 -c 'from baseline import check_gpu; print(check_gpu())' > "$out/external-trace-$variant-preflight.txt"
    docker run --rm --network none --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro \
        -v "$workspace:/ws" -e "SEGGPT_MEMORY_EXPERIMENT=$variant" \
        --entrypoint /usr/bin/strace seggpt-i54-strace:local -f -qq -y -e trace=openat,mmap,munmap \
        -o "/ws/output/i54/external-trace-$variant.log" /ws/output/i54/bin/seggpt_rs \
        --ep cuda --case bike-packing-n1 --model-dir /ws/output/i54/external-onnx \
        --output "/ws/output/i54/external-trace-$variant-case" > "$out/external-trace-$variant-run.log" 2>&1
    rg -m 3 'mmap\(.*seggpt_n1\.onnx\.data' "$out/external-trace-$variant.log" || true
done
