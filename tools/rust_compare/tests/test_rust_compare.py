import unittest

import numpy as np

from compare import aggregate, mask_metrics, preproc_difference


class CompareTest(unittest.TestCase):
    def test_agreement_boundary_and_iou(self):
        base = np.ones((1, 1000), dtype=bool)
        observed = base.copy()
        observed[0, 0] = False
        self.assertEqual(
            mask_metrics(observed, base),
            {"agreement": .999, "agreement_pass": True, "iou_fp32": .999},
        )
        observed[0, 1] = False
        self.assertFalse(mask_metrics(observed, base)["agreement_pass"])
        self.assertEqual(mask_metrics(~base, ~base)["iou_fp32"], 1.0)

    def test_pooled_latency_reports_median_and_percentiles(self):
        row = {"agreement_pass": True, "agreement": 1.0, "iou_fp32": 1.0,
               "iou_gt": 1.0, "pred_max_abs": 0.0, "pred_mean_abs": 0.0}
        result = aggregate([
            {**row, "latency_ms": {"session_ms": [0, 20, 40]}},
            {**row, "latency_ms": {"session_ms": [10, 30, 50]}},
        ])
        self.assertEqual(
            {key: result.get(key, {}).get("session_ms") for key in ("p10_ms", "median_ms", "p90_ms")},
            {"p10_ms": 5.0, "median_ms": 25.0, "p90_ms": 45.0},
        )

    def test_rgb_differences_count_pixels(self):
        expected = np.zeros((1, 2, 3), dtype=np.uint8)
        observed = expected.copy()
        observed[0, 0] = [1, 2, 3]
        self.assertEqual(preproc_difference(observed, expected), 1)


if __name__ == "__main__":
    unittest.main()
