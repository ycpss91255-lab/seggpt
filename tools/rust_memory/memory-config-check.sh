#!/usr/bin/env bash
set -euo pipefail
workspace=$(bash tools/deploy_quant/workspace.sh)
revision=${1:-HEAD}
stage=$(mktemp -d "$workspace/.cache/i54/memory-config.XXXXXXXX")
git archive "$revision" rust/seggpt_rs rust/ort-env.sh | tar -x -C "$stage"
cp rust/seggpt_rs/tests/memory_config.rs "$stage/rust/seggpt_rs/tests/"
# Cargo 依來源 mtime 判斷是否重編，重放舊提交時仍要編譯該快照。
find "$stage/rust/seggpt_rs" -type f -exec touch {} +
docker run --rm --network none -v "$workspace:/ws" -w "/ws/${stage#"$workspace"/}" \
    -e RUSTUP_HOME=/ws/.cache/i44-rustup -e CARGO_HOME=/ws/.cache/i44-cargo \
    -e CARGO_TARGET_DIR=/ws/.cache/i54-review-memory-target \
    seggpt-rust-spike:local bash rust/ort-env.sh cargo test --locked --offline \
    --manifest-path rust/seggpt_rs/Cargo.toml --test memory_config -- --include-ignored
