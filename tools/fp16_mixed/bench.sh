#!/usr/bin/env bash
set -euo pipefail

config=$1
cache=$2
runner=/ws/.cache/fp16-mixed/target/release/seggpt_rs
out="/ws/output/fp16-mixed/$config"
scratch=$(mktemp -d "$cache/engines.XXXXXX")
mkdir -p "$out"
case "$config" in
    tensorrt|tensorrt-fp16|tensorrt-fp16-layernorm)
        ep=$config
        model=()
        ;;
    autocast|attention-fp32|decoder-fp32|last4-fp32|early-mlp-fp16)
        ep=tensorrt-mixed
        model=(--model-dir "$scratch")
        for n in 1 2; do
            PYTHONPATH="/ws/.cache/fp16-mixed/python:$PWD/tools/onnx_export" \
                NVIDIA_TF32_OVERRIDE=0 python tools/fp16_mixed/build_engine.py \
                "$config" "$n" "$scratch" "$out" 2>&1 | tee "$out/build-n$n.log"
        done
        ;;
    *) echo "不支援的配置 $config" >&2; exit 1 ;;
esac

for n in 1 2; do
    if [[ "$ep" != tensorrt-mixed ]]; then
        ORT_LOG=info SEGGPT_ORT_PROFILE_PREFIX="$out/cold" "$runner" --ep "$ep" --engine-cache "$scratch" --n "$n" \
            --sweep --output "$out/probe" 2>&1 | tee "$out/cold-n$n.log" >/dev/null
    fi
    "$runner" --ep "$ep" --engine-cache "$scratch" --n "$n" "${model[@]}" \
        --output "$out" 2>&1 | tee "$out/run-n$n.log"
done
