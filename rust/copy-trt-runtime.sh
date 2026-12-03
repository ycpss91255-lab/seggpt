#!/usr/bin/env bash
set -euo pipefail
source_dir=${1:?需要 TensorRT 套件目錄}
destination=${2:?需要 runtime 目錄}
resources=${3:?請指定 linux 或 prebuilt}
case "$resources" in
    linux|prebuilt) ;;
    *) echo "不支援的 TensorRT builder 資源設定 $resources" >&2; exit 2 ;;
esac

test -e "$source_dir/libnvinfer.so.10"
test -e "$source_dir/libnvinfer_plugin.so.10"
test -e "$source_dir/libnvonnxparser.so.10"
mkdir -p "$destination"
for library in "$source_dir"/lib*.so*; do
    case "${library##*/}" in
        libnvinfer_builder_resource_win*) continue ;;
        libnvinfer_builder_resource_*)
            if [[ "$resources" == prebuilt ]]; then
                continue
            fi
            ;;
    esac
    cp -a -- "$library" "$destination/"
done
