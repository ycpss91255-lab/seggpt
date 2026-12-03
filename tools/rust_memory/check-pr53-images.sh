#!/usr/bin/env bash
set -uo pipefail
workspace=$(bash tools/deploy_quant/workspace.sh)
imagefile=tools/rust_memory/docker/Pr53.Dockerfile
paths=(--network none -v "$workspace:/ws")
gpu=(--device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro)
checkout="/ws/$(realpath --relative-to="$workspace" .)"
tools=(docker run --rm "${paths[@]}" -e PYTHONDONTWRITEBYTECODE=1 seggpt-rust-spike:local python)
smoke=/ws/output/i54/pr53-runtime-smoke.py
mkdir -p "$workspace/output/i54"
git show 461a4fa450a149f39cfd9c27eef26f484c9fd088:rust/runtime-smoke.py \
    > "$workspace/output/i54/pr53-runtime-smoke.py" || exit
check_gpu() {
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools/rust_memory:tools/deploy_quant \
        python3 -c 'from baseline import check_gpu; print(check_gpu())'
}
verify_cases() {
    local name=$1
    local ep=$2
    local model_dir=$3
    local binary=${4:-/usr/local/bin/seggpt_rs}
    local target="$workspace/output/i54/$name"
    mkdir -p "$target"
    check_gpu > "$target/cases-preflight.txt" || return
    docker run --rm "${paths[@]}" "${gpu[@]}" \
        --entrypoint "$binary" "$image" --ep "$ep" --model-dir "$model_dir" \
        --engine-cache /ws/.cache/i54/epcontext/engines --output "/ws/output/i54/$name/cases" \
        > "$target/cases.log" 2>&1 || return
    just rust-memory-verify "$name"
}
for resources in linux prebuilt; do
    name="pr53-$resources"
    image="seggpt-i54-$name:local"
    out="$workspace/output/i54/$name"
    mkdir -p "$out/smoke"
    docker build --network none --build-arg "TRT_BUILDER_RESOURCES=$resources" -t "$image" \
        -f "$imagefile" rust > "$out/build.log" 2>&1 || continue
    docker image inspect "$image" > "$out/image.json"
    docker history --no-trunc --format '{{json .}}' "$image" > "$out/history.jsonl"
    docker run --rm "${paths[@]}" "$image" --help > "$out/help.log" || continue
    "${tools[@]}" "$smoke" prepare "$checkout/test/assets" "/ws/output/i54/$name/smoke" || continue
    check_gpu > "$out/hmbb-preflight.txt" || continue
    docker run --rm "${paths[@]}" "${gpu[@]}" "$image" /ws/output/i39/models \
        "/ws/output/i54/$name/smoke/hmbb_3.png" "/ws/output/i54/$name/smoke/mask.png" \
        "/ws/output/i54/$name/smoke/hmbb_1.png" "/ws/output/i54/$name/smoke/hmbb_1_mask.png" \
        "/ws/output/i54/$name/smoke/hmbb_2.png" "/ws/output/i54/$name/smoke/hmbb_2_mask.png" \
        > "$out/hmbb-runtime.log" 2>&1 || continue
    "${tools[@]}" "$smoke" check "$checkout/test/assets" "/ws/output/i54/$name/smoke" > "$out/hmbb-check.log"
    verify_cases "$name" cuda /ws/output/onnx || printf '請讀 %s 的 CUDA 驗收\n' "$name"
    if [[ "$resources" == linux ]]; then
        verify_cases default-cuda cuda /ws/output/onnx /ws/output/i54/bin/seggpt_rs
    elif [[ -f "$workspace/.cache/i54/epcontext/seggpt_n2.onnx" ]]; then
        verify_cases "$name-trt" tensorrt /ws/.cache/i54/epcontext || printf '請讀 %s 的 TensorRT 驗收\n' "$name"
        verify_cases default-trt tensorrt /ws/.cache/i54/epcontext /ws/output/i54/bin/seggpt_rs
    fi
done
