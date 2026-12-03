#!/usr/bin/env bash
set -euo pipefail
workspace=$(bash tools/deploy_quant/workspace.sh)
out="$workspace/output/i54"
mkdir -p "$out"
inventory() (
    label=$1
    image=$2
    docker image inspect "$image" > "$out/$label-inspect.json"
    docker history --no-trunc --format '{{json .}}' "$image" > "$out/$label-history.jsonl"
    container=$(docker create "$image")
    trap 'docker rm "$container" >/dev/null' EXIT
    docker cp "$container:/opt/." - | tar -tvf - > "$out/$label-opt-files.txt"
    docker cp "$container:/usr/local/bin/." - | tar -tvf - > "$out/$label-bin-files.txt"
    docker cp "$container:/usr/bin/." - | tar -tvf - > "$out/$label-os-bin-files.txt"
)
inventory pr53 seggpt-i40-runtime:local
inventory i44-rust seggpt-i44-rust:local
