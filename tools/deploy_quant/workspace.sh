#!/usr/bin/env bash
set -euo pipefail
root=${SEGGPT_WORKSPACE:-$(pwd -P)}
while [[ ! -d "$root/data/testset" && -z ${SEGGPT_WORKSPACE:-} && "$root" != / ]]; do
    root=$(dirname "$root")
done
if [[ ! -d "$root/data/testset" ]]; then
    echo "找不到 data/testset，請設定 SEGGPT_WORKSPACE" >&2
    exit 1
fi
cd "$root"
pwd -P
