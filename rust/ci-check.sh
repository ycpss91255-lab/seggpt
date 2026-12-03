#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/seggpt_rs"
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
