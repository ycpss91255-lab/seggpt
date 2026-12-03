"""將固定 N 的 ONNX 權重寫成分頁對齊的 external data。"""

import argparse
import os
from pathlib import Path

import onnx
from onnx.external_data_helper import set_external_data


def externalize(source, destination):
    model = onnx.load(source)
    page = os.sysconf("SC_PAGE_SIZE")
    data = destination.with_suffix(".onnx.data")
    with data.open("wb") as stream:
        for initializer in model.graph.initializer:
            raw = initializer.raw_data
            if len(raw) < 128:
                continue
            offset = (stream.tell() + page - 1) // page * page
            stream.seek(offset)
            stream.write(raw)
            set_external_data(initializer, data.name, offset=offset, length=len(raw))
            initializer.ClearField("raw_data")
    onnx.save(model, destination)
    onnx.checker.check_model(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    for n in (1, 2):
        name = f"seggpt_n{n}.onnx"
        externalize(args.source / name, args.destination / name)
