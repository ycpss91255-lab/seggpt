"""為 autocast 對照組產生逐算子精度規則。"""
from enum import Enum
import re


class Policy(Enum):
    STRONG_FP32 = "strong-fp32"
    AUTOCAST = "autocast"
    ATTENTION_FP32 = "attention-fp32"
    DECODER_FP32 = "decoder-fp32"
    LAST4_FP32 = "last4-fp32"
    EARLY_MLP_FP16 = "early-mlp-fp16"


def parse_policy(name):
    return Policy(name)


def fp16_nodes(nodes, policy):
    if policy == Policy.STRONG_FP32:
        return set()
    selected = set()
    for node in nodes:
        if node.op_type not in {"Conv", "Gemm", "MatMul"}:
            continue
        path = node.name.removeprefix("/model")
        if policy == Policy.EARLY_MLP_FP16 and not re.match(r"/blocks\.(?:[0-9]|1[01])/mlp/", path):
            continue
        # 擴大 FP32 到 QK 與 AV，保留 qkv/proj 線性投影。
        if policy != Policy.AUTOCAST and re.search(r"/attn/MatMul(?:_\d+)?$", path):
            continue
        if policy in {Policy.DECODER_FP32, Policy.LAST4_FP32} and path.startswith("/decoder"):
            continue
        if policy == Policy.LAST4_FP32 and re.match(r"/blocks\.2[0-3]/", path):
            continue
        selected.add(node.name)
    return selected
