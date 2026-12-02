import unittest

import numpy as np

from compare import mask_metrics, preproc_difference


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

    def test_rgb_differences_count_pixels(self):
        expected = np.zeros((1, 2, 3), dtype=np.uint8)
        observed = expected.copy()
        observed[0, 0] = [1, 2, 3]
        self.assertEqual(preproc_difference(observed, expected), 1)


if __name__ == "__main__":
    unittest.main()
