#!/usr/bin/env bash
set -euo pipefail
workspace=$(bash tools/deploy_quant/workspace.sh)
commit=857095f93e440d23160f073ec117834131214219
out="$workspace/output/i44"
mkdir -p .cache
stage=$(mktemp -d "$(pwd -P)/.cache/i44-source.XXXXXXXX")
git archive "$commit" rust/seggpt_rs | tar -x -C "$stage"
crate="$stage/rust/seggpt_rs"
mkdir -p "$crate/src/bin" "$out/binaries"
cp tools/deploy_quant/worker.rs "$crate/src/bin/deploy_quant.rs"
docker run --rm -v "$workspace:/ws" \
    -e "I44_TOOLS=/ws/$(realpath --relative-to="$workspace" tools/deploy_quant)" -w "/ws/${crate#"$workspace"/}" \
    -e CARGO_HOME=/ws/.cache/i44-cargo -e CARGO_TARGET_DIR=/ws/.cache/i44-target \
    -e RUSTUP_HOME=/ws/.cache/i44-rustup seggpt-rust-spike:local bash -euc '
    rustc --version
    cargo build --locked --release --bin deploy_quant
    cp "$CARGO_TARGET_DIR/release/deploy_quant" /ws/output/i44/binaries/
    strip /ws/output/i44/binaries/deploy_quant
    cargo tree --locked --edges normal --no-dedupe --prefix none --format "{p}" \
        | python "$I44_TOOLS/counts.py" > /ws/output/i44/cargo-tree.txt
'
printf '%s\n' "$commit" > "$out/rust-revision.txt"
printf '%s\n' "/ws/${crate#"$workspace"/}" > "$out/rust-source.txt"
