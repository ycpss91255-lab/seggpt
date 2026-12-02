"""只在 spike 工具內補足模型載入的相依項目。"""
import os
import sys
from types import ModuleType

import torch

from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[2]
ROOT = CHECKOUT.parents[1]

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

detectron2 = ModuleType("detectron2")
detectron2.layers = ModuleType("detectron2.layers")
detectron2.layers.CNNBlockBase = type("CNNBlockBase", (torch.nn.Module,), {})
sys.modules["detectron2"] = detectron2
sys.modules["detectron2.layers"] = detectron2.layers

from seggpt.api import SegGPTBackend


def backend():
    return SegGPTBackend(ROOT / "model/seggpt_vit_large.pth",
                         CHECKOUT / "model/seggpt_vit_large.yaml")
