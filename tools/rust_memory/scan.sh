#!/usr/bin/env bash
set -euo pipefail
workspace=$(bash tools/deploy_quant/workspace.sh)
cache="$workspace/.cache/i54/trivy"
out="$workspace/output/i54/deployment"
if [[ $# != 2 || ! "$1" =~ ^[a-z0-9][a-z0-9-]*$ ]]; then
    echo '需要掃描標籤與映像名稱' >&2
    exit 2
fi
label=$1
image=$2
mkdir -p "$out" "$cache"
if [[ ! -f "$cache/db/trivy.db" ]]; then
    cp -a --reflink=auto "$workspace/.cache/i44-trivy/db" "$cache/"
fi
docker image inspect --format '{{json .}}' "$image" > "$out/image-$label.json"
docker image save -o "$cache/$label.tar" "$image"
docker run --rm --network none -v "$workspace:/ws" seggpt-i44-trivy:local \
    --cache-dir /ws/.cache/i54/trivy image --skip-db-update --offline-scan --scanners vuln \
    --input "/ws/.cache/i54/trivy/$label.tar" --format json \
    --output "/ws/output/i54/deployment/trivy-$label.json"
