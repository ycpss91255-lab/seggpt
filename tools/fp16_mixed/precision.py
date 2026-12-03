"""為 autocast 對照組產生逐算子精度規則。"""
from enum import Enum
import re


class Policy(Enum):
    AUTOCAST = "autocast"
    DECODER_FP32 = "decoder-fp32"
    LAST4_FP32 = "last4-fp32"


def parse_policy(name):
    return Policy(name)


def fp16_nodes(nodes, policy):
    selected = set()
    for node in nodes:
        if node.op_type not in {"Conv", "Gemm", "MatMul"}:
            continue
        # QK 與 AV 使用 FP32。線性投影 qkv/proj 仍可使用 FP16。
        if re.search(r"/attn/MatMul(?:_\d+)?$", node.name):
            continue
        if policy != Policy.AUTOCAST and node.name.startswith("/decoder"):
            continue
        if policy == Policy.LAST4_FP32 and re.match(r"/blocks\.2[0-3]/", node.name):
            continue
        selected.add(node.name)
    return selected
