#!/usr/bin/env bash
set -euo pipefail
workspace=$(bash tools/deploy_quant/workspace.sh)
out=$(mktemp -d "$workspace/output/i54/review-api.XXXXXXXX")
stage=$(mktemp -d "$workspace/.cache/i54/review-api.XXXXXXXX")
git archive HEAD rust test/assets | tar -x -C "$stage"

mkdir -p "$out/workspace/output/i39"
ln -s /ws/data "$out/workspace/data"
for path in cases.json torch models; do
    ln -s "/ws/output/i39/$path" "$out/workspace/output/i39/$path"
done

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools/rust_memory:tools/deploy_quant \
    python3 -c 'from baseline import check_gpu; print(check_gpu())' > "$out/preflight.txt"
git rev-parse HEAD > "$out/revision.txt"
printf '%s\n' "$out"

docker run --rm --network none --device /dev/dxg \
    -v /usr/lib/wsl:/usr/lib/wsl:ro -v "$workspace:/ws" \
    -w "/ws/${stage#"$workspace"/}" \
    -e "SEGGPT_WORKSPACE=/ws/${out#"$workspace"/}/workspace" \
    -e CARGO_HOME=/ws/.cache/i44-cargo -e RUSTUP_HOME=/ws/.cache/i44-rustup \
    -e CARGO_TARGET_DIR=/ws/.cache/i54-review-api-target -e OMP_NUM_THREADS=4 \
    seggpt-rust-spike:local bash rust/ort-env.sh cargo test \
    --manifest-path rust/seggpt_rs/Cargo.toml --locked --offline --release \
    --test api_gpu -- --ignored --nocapture 2>&1 | tee "$out/api-gpu.log"
