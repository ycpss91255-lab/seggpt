#!/usr/bin/env bash
set -euo pipefail
workspace=$(bash tools/deploy_quant/workspace.sh)
mkdir -p "$workspace/.cache/i54" "$workspace/output/i54/bin"
stage=$(mktemp -d "$workspace/.cache/i54/experiment.XXXXXXXX")
mkdir "$stage/seggpt_rs"
cp -r rust/seggpt_rs/{Cargo.toml,Cargo.lock,rust-toolchain.toml,src} "$stage/seggpt_rs/"
mkdir -p "$stage/seggpt_rs/src/bin"
cp tools/rust_memory/worker.rs "$stage/seggpt_rs/src/bin/rust_memory.rs"
docker run --rm --network none -v "$workspace:/ws" -w "/ws/${stage#"$workspace"/}/seggpt_rs" \
    -e RUSTUP_HOME=/ws/.cache/i44-rustup -e CARGO_HOME=/ws/.cache/i44-cargo \
    -e CARGO_TARGET_DIR=/ws/.cache/i54-target seggpt-i54-toolchain:local bash -euc '
        cargo build --locked --offline --release --bins
        install "$CARGO_TARGET_DIR"/release/{rust_memory,seggpt_rs} /ws/output/i54/bin/
    '
