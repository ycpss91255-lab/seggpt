import unittest
from types import SimpleNamespace

from precision import fp16_nodes, parse_policy


class PrecisionTests(unittest.TestCase):
    def test_policy_and_fp32_exclusions(self):
        def node(name, op_type):
            return SimpleNamespace(name=name, op_type=op_type)

        nodes = [
            node("/model/blocks.0/attn/qkv/MatMul", "MatMul"),
            node("/model/blocks.0/attn/MatMul", "MatMul"),
            node("/model/blocks.0/attn/Softmax", "Softmax"),
            node("/model/blocks.0/norm1/ReduceMean", "ReduceMean"),
            node("/model/blocks.23/attn/proj/MatMul", "MatMul"),
            node("/model/decoder_embed/MatMul", "MatMul"),
            node("/model/patch_embed/proj/Conv", "Conv"),
        ]
        self.assertEqual(fp16_nodes(nodes, parse_policy("autocast")), {
            nodes[0].name, nodes[1].name, nodes[4].name, nodes[5].name, nodes[6].name,
        })
        self.assertEqual(fp16_nodes(nodes, parse_policy("attention-fp32")), {
            nodes[0].name, nodes[4].name, nodes[5].name, nodes[6].name,
        })
        self.assertEqual(fp16_nodes(nodes, parse_policy("decoder-fp32")), {
            nodes[0].name, nodes[4].name, nodes[6].name,
        })
        self.assertEqual(fp16_nodes(nodes, parse_policy("last4-fp32")), {
            nodes[0].name, nodes[6].name,
        })
        with self.assertRaises(ValueError):
            parse_policy("unknown")

    def test_early_mlp_policy_leaves_all_attention_and_patch_embedding_in_fp32(self):
        paths = [
            "/model/blocks.0/mlp/fc1/MatMul",
            "/model/blocks.11/mlp/fc2/MatMul",
            "/model/blocks.12/mlp/fc1/MatMul",
            "/model/blocks.0/attn/qkv/MatMul",
            "/model/patch_embed/proj/Conv",
        ]
        nodes = [SimpleNamespace(name=path, op_type=path.rsplit("/", 1)[1]) for path in paths]
        self.assertEqual(fp16_nodes(nodes, parse_policy("early-mlp-fp16")), set(paths[:2]))

    def test_strong_fp32_selects_no_fp16_operations(self):
        nodes = [SimpleNamespace(name="/model/decoder_embed/MatMul", op_type="MatMul")]
        self.assertEqual(fp16_nodes(nodes, parse_policy("strong-fp32")), set())
