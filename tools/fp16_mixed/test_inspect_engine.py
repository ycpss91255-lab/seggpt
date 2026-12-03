import unittest

from inspect_engine import summarize_layers


class InspectorTests(unittest.TestCase):
    def test_counts_runtime_formats_and_preserves_mixed_or_unknown(self):
        def tensor(format_name):
            return {"Format/Datatype": format_name}

        layers = [
            {"Inputs": [tensor("Half")], "Outputs": [tensor("FP16")]},
            {"Inputs": [tensor("Float")], "Outputs": [tensor("FP32")]},
            {"Inputs": [tensor("Half")], "Outputs": [tensor("Float")]},
            {"Name": "fused_kernels", "Inputs": [tensor("Float")], "Outputs": [tensor("Float")],
             "LayerType": "Myelin"},
            {"Inputs": [tensor("Int32")]},
        ]
        self.assertEqual(summarize_layers(layers), {
            "fp16": 1, "fp32": 1, "mixed": 1, "fused": 1, "unknown": 1,
        })

    def test_explicit_fusion_does_not_claim_internal_precision(self):
        result = summarize_layers([{
            "LayerType": "fusion",
            "Inputs": [{"Format/Datatype": "Half"}],
            "Outputs": [{"Format/Datatype": "Half"}],
        }])
        self.assertEqual((result["fused"], result["fp16"]), (1, 0))
