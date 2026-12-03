import unittest
from types import SimpleNamespace

from precision import fp16_nodes, parse_policy


class PrecisionTests(unittest.TestCase):
    def test_policy_and_fp32_exclusions(self):
        def node(name, op_type):
            return SimpleNamespace(name=name, op_type=op_type)

        nodes = [
            node("/blocks.0/attn/qkv/MatMul", "MatMul"),
            node("/blocks.0/attn/MatMul", "MatMul"),
            node("/blocks.0/attn/Softmax", "Softmax"),
            node("/blocks.0/norm1/ReduceMean", "ReduceMean"),
            node("/blocks.23/attn/proj/MatMul", "MatMul"),
            node("/decoder_embed/MatMul", "MatMul"),
            node("/patch_embed/proj/Conv", "Conv"),
        ]
        self.assertEqual(fp16_nodes(nodes, parse_policy("autocast")), {
            nodes[0].name, nodes[4].name, nodes[5].name, nodes[6].name,
        })
        self.assertEqual(fp16_nodes(nodes, parse_policy("last4-fp32")), {
            nodes[0].name, nodes[6].name,
        })
        with self.assertRaises(ValueError):
            parse_policy("unknown")
