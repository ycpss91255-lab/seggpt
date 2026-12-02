"""以 repo 的 SegGPT backend 執行一次 FP32 推論。"""
import json
import sys
from pathlib import Path
from types import ModuleType

import cv2
import torch


def checkpoint(event, expected):
    print(event, flush=True)
    if input() != expected:
        raise RuntimeError(f"預期收到 {expected}")


def main(case_id):
    # 此模型的 residual_block_indexes 為空，CNNBlockBase 不會實例化。
    detectron2 = ModuleType("detectron2")
    detectron2.layers = ModuleType("detectron2.layers")
    detectron2.layers.CNNBlockBase = type("CNNBlockBase", (torch.nn.Module,), {})
    sys.modules.update({"detectron2": detectron2, "detectron2.layers": detectron2.layers})
    from seggpt.api import SegGPTBackend

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data = Path("/ws/data/testset")
    cases = json.loads((data / "cases.json").read_text())
    case = next(case for case in cases if case["id"] == case_id)
    target = cv2.cvtColor(cv2.imread(str(data / case["target"])), cv2.COLOR_BGR2RGB)
    refs = [
        cv2.cvtColor(cv2.imread(str(data / ref["image"])), cv2.COLOR_BGR2RGB)
        for ref in case["refs"]
    ]
    masks = [
        cv2.imread(str(data / ref["mask"]), cv2.IMREAD_GRAYSCALE) > 0 for ref in case["refs"]
    ]
    backend = SegGPTBackend(
        "/ws/model/seggpt_vit_large.pth", "/app/model/seggpt_vit_large.yaml",
    )
    if not backend._device_is_cuda():
        raise RuntimeError("Python backend 需要 CUDA")
    torch.cuda.synchronize()
    checkpoint("IDLE", "RUN")
    print("INFER", flush=True)
    backend.infer(target, refs, masks)
    checkpoint("DONE", "EXIT")


if __name__ == "__main__":
    main(sys.argv[1])
