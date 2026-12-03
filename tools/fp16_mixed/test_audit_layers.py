import unittest

from audit_layers import audit


class LayerAuditTests(unittest.TestCase):
    def test_tracks_exact_onnx_names_and_fused_fp32_boundaries(self):
        def layer(source, data_type, layer_type="matrix_multiply"):
            return {
                "Name": source + "_myl0_1",
                "LayerType": layer_type,
                "Metadata": f"[ONNX Layer: {source}]",
                "Inputs": [{"Format/Datatype": data_type}],
                "Outputs": [],
            }

        layers = [
            layer("/attn/MatMul_1", "Half"),
            layer("/attn/MatMul", "Float", "kgen"),
        ]
        result = audit(layers, ["/attn/MatMul", "/attn/MatMul_1", "/missing"])
        self.assertEqual(result["node_counts"], {
            "has_fp16_boundary": 1, "fp32_boundary_only": 1, "no_typed_boundary": 0,
            "unmapped": 1,
        })
        self.assertEqual(result["boundary_counts"]["fp32"], 1)
        self.assertEqual(result["nodes"]["/attn/MatMul"]["layers"], [1])
