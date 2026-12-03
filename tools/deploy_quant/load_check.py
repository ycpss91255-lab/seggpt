"""比較受控 callback 標記在 PyTorch 與 ONNX 的載入結果。"""
import json
import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch
from onnx import TensorProto, helper

from marker import marker_created


def fixture_callback():
    Path("pickle-marker").write_text("本地測試 callback\n")
    return 1


class Fixture:
    def __reduce__(self):
        return fixture_callback, ()


def main():
    out = Path("/ws/output/i44")
    with TemporaryDirectory(prefix="load-", dir=out) as folder:
        os.chdir(folder)
        torch.save(Fixture(), "fixture.pth")
        marker = Path("pickle-marker")

        def restricted_load():
            try:
                torch.load("fixture.pth", weights_only=True)
            except pickle.UnpicklingError:
                return
            raise AssertionError("預期拒絕 fixture callback")

        restricted = marker_created(marker, restricted_load)
        graph = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "fixture",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.metadata_props.add(key="fixture_hex", value=Path("fixture.pth").read_bytes().hex())
        onnx.save(model, "fixture.onnx")

        def load_onnx():
            loaded = onnx.load("fixture.onnx")
            onnx.checker.check_model(loaded)
            assert bytes.fromhex(loaded.metadata_props[0].value) == Path("fixture.pth").read_bytes()

        protobuf = marker_created(marker, load_onnx)
        unrestricted = marker_created(marker, lambda: torch.load("fixture.pth", weights_only=False))
        result = {
            "torch_version": torch.__version__,
            "onnx_version": onnx.__version__,
            "torch_weights_only_true_marker": restricted,
            "torch_weights_only_false_marker": unrestricted,
            "onnx_metadata_marker": protobuf,
        }
        (out / "model-load.json").write_text(json.dumps(result, indent=2) + "\n")
        if (restricted, unrestricted, protobuf) != (False, True, False):
            raise AssertionError(result)


if __name__ == "__main__":
    main()
