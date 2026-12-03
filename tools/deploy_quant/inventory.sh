#!/usr/bin/env bash
set -euo pipefail
workspace=$(bash tools/deploy_quant/workspace.sh)
out="$workspace/output/i44"
mkdir -p "$out"
if [[ ${1:-} == python-slim ]]; then
    image=seggpt-i44-python-slim:local
    docker image inspect "$image" > "$out/python-slim-image.json"
    docker history --no-trunc --format '{{json .}}' "$image" > "$out/python-slim-layers.jsonl"
    docker image ls "$image" > "$out/python-slim-image-list.txt"
    # 最終映像不安裝 pip，直接讀取 pip 安裝留下的 distribution metadata。
    docker run --rm --entrypoint python "$image" -c '
import importlib.metadata
import json
packages = sorted(
    ({"name": d.metadata["Name"], "version": d.version} for d in importlib.metadata.distributions()),
    key=lambda package: package["name"].lower(),
)
assert not {"conda", "pip", "setuptools", "wheel", "torchaudio"} & {
    package["name"].lower() for package in packages
}
print(json.dumps(packages, indent=2))
' > "$out/python-slim-pip-list.json"
    docker run --rm --entrypoint python "$image" -c \
        'import torch; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version())' \
        > "$out/python-slim-native-versions.txt"
    exit
fi
for implementation in python rust; do
    image="seggpt-i44-$implementation:local"
    docker image inspect "$image" > "$out/$implementation-image.json"
    docker history --no-trunc --format '{{json .}}' "$image" > "$out/$implementation-layers.jsonl"
done
docker run --rm --entrypoint python seggpt-i44-python:local -m pip list --format=json \
    > "$out/pip-list.json"
docker run --rm --entrypoint python seggpt-i44-python:local -c \
    'import torch; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version())' \
    > "$out/python-native-versions.txt"
docker run --rm --entrypoint /bin/sh seggpt-i44-python:local -c '
    find /opt/conda -name "libcu*.so*" -o -name "libnv*.so*" -o -name "libtorch*.so*" |
        sort
' > "$out/python-native-libraries.txt"
docker run --rm --entrypoint /bin/sh seggpt-i44-rust:local -c '
    find /opt \( -type f -o -type l \) | sort
    ldd /usr/local/bin/deploy_quant
' > "$out/rust-native-libraries.txt"
PYTHONDONTWRITEBYTECODE=1 python3 tools/deploy_quant/summarize.py "$out"
