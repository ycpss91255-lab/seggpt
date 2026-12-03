#!/usr/bin/env bash
set -euo pipefail

if [[ "$1" == --plan ]]; then
    printf '%s\n' "$3/engines/$2" "$4/$2/nvidia-smi.log"
    exit
fi

config=$1
cache=$2
runner=/ws/.cache/fp16-mixed/target/release/seggpt_rs
root=/ws/output/fp16-mixed
out="$root/$config"
scratch="$cache/engines/$config"
export PYTHONPATH="$cache/python:$PWD/tools/onnx_export"
export NVIDIA_TF32_OVERRIDE=0

case "$config" in
    tensorrt|tensorrt-fp16|tensorrt-fp16-layernorm)
        ep=$config
        model=()
        mkdir -p "$scratch" "$out"
        # 重跑以相同配置目錄冷建置，只清除此配置的 engine 和 profile。
        find "$scratch" -maxdepth 1 -type f \
            \( -name 'seggpt_n[12]_*.engine' -o -name 'seggpt_n[12]_*.profile' \) -delete
        ;;
    strong-fp32|autocast|attention-fp32|decoder-fp32|last4-fp32|early-mlp-fp16)
        ep=tensorrt-mixed
        model=(--model-dir "$scratch")
        mkdir -p "$scratch" "$out"
        for n in 1 2; do
            python tools/fp16_mixed/build_engine.py \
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
    python tools/fp16_mixed/inspect_engine.py "$scratch" "$n" "$out/layer-info-n$n.json"
done
