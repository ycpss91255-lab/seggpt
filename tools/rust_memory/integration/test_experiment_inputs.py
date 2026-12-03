from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper, numpy_helper

from externalize import externalize
from verify import verify


class ExperimentInputsTest(unittest.TestCase):
    def test_externalization_preserves_weights_and_aligns_offsets(self):
        arrays = [np.arange(100, dtype=np.float32), np.arange(111, dtype=np.float32)]
        model = helper.make_model(helper.make_graph(
            [], "weights", [], [],
            [numpy_helper.from_array(array, name=f"w{i}") for i, array in enumerate(arrays)],
        ))
        with TemporaryDirectory() as folder:
            source = Path(folder) / "source.onnx"
            dest = Path(folder) / "seggpt_n1.onnx"
            onnx.save(model, source)
            externalize(source, dest)
            metadata = onnx.load(dest, load_external_data=False)
            offset = dict((item.key, item.value) for item in metadata.graph.initializer[1].external_data)
            self.assertGreater(int(offset["offset"]), 400)
            self.assertEqual(int(offset["offset"]) % 4096, 0)
            restored = onnx.load(dest)
            for tensor, array in zip(restored.graph.initializer, arrays):
                np.testing.assert_array_equal(numpy_helper.to_array(tensor), array)

    def test_verify_applies_threshold_per_case(self):
        base = np.zeros((10, 100), dtype=bool)
        one_pixel = base.copy()
        one_pixel[0, 0] = True
        two_pixels = one_pixel.copy()
        two_pixels[0, 1] = True
        latencies = {"session_ms": [1, 3]}
        with (
            patch("verify.cases", return_value=[{"id": key, "refs": [1]} for key in ("a", "b", "c")]),
            patch("verify.read_result", side_effect=[
                (base, None, latencies), (one_pixel, None, latencies),
                (base, None, latencies), (two_pixels, None, latencies),
                (base, None, latencies), None,
            ]),
        ):
            result = verify(Path("unused"))
        self.assertEqual(result["passed"], 1)
        self.assertEqual(result["total"], 3)
        self.assertEqual(result["cases"]["a"]["median_ms"]["session_ms"], 2)
        self.assertIn("error", result["cases"]["c"])
