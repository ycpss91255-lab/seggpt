#!/usr/bin/env bash
set -euo pipefail

recipe=$(realpath "$(dirname "$0")/../justfile")
workspace=$(mktemp -d)
trap 'rm -rf -- "$workspace"' EXIT
checkout="$workspace/src/seggpt"
mkdir -p "$checkout/rust" "$workspace/data/testset"
cp "$recipe" "$checkout/rust/justfile"
derived=$(env -u SEGGPT_WORKSPACE just -f "$checkout/rust/justfile" --evaluate workspace)
if [[ "$derived" != "$workspace" ]]; then
    echo "預期由 repo 推導 workspace=$workspace，實際值=$derived" >&2
    exit 1
fi
