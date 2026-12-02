import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bench_reference import run


class BenchReferenceTest(unittest.TestCase):
    def test_round_output_preserves_model_lookup(self):
        model_paths, writes = [], []
        module = SimpleNamespace(OUTPUT=Path("/ws/output"), save_result=writes.append)

        def measure():
            model_paths.append(module.OUTPUT / "onnx/seggpt_n1.onnx")
            module.save_result(module.OUTPUT / "ort-py")

        module.main = measure
        with patch("bench_reference.import_module", return_value=module):
            run("ort_py", Path("/ws/output/rust-interleaved/round-1"))
        self.assertEqual(model_paths, [Path("/ws/output/onnx/seggpt_n1.onnx")])
        self.assertEqual(writes, [Path("/ws/output/rust-interleaved/round-1/ort-py")])
