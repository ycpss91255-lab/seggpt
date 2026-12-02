#!/usr/bin/env bash
set -euo pipefail

recipe=$(realpath "$(dirname "$0")/../justfile")
workspace=$(mktemp -d)
trap 'rm -rf -- "$workspace"' EXIT
mkdir -p "$workspace/data/testset"

for layout in src .worktree/feat-36-rust-ort; do
    checkout="$workspace/$layout"
    mkdir -p "$checkout/rust"
    cp "$recipe" "$checkout/rust/justfile"
    derived=$(env -u SEGGPT_WORKSPACE just -f "$checkout/rust/justfile" --evaluate rust_dir)
    if [[ "$derived" != "/ws/$layout/rust" ]]; then
        echo "預期容器路徑 /ws/$layout/rust，實際值 $derived" >&2
        exit 1
    fi
done

mv "$workspace/data/testset" "$workspace/data/testset.hidden"
derived=$(SEGGPT_WORKSPACE="$workspace" just -f "$checkout/rust/justfile" --evaluate workspace)
if [[ "$derived" != "$workspace" ]]; then
    echo "預期 SEGGPT_WORKSPACE=$workspace，實際值 $derived" >&2
    exit 1
fi
if env -u SEGGPT_WORKSPACE just -f "$checkout/rust/justfile" --evaluate workspace; then
    echo "找不到 data/testset 時應要求設定 SEGGPT_WORKSPACE" >&2
    exit 1
fi
