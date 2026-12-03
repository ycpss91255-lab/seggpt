import json
import tempfile
import unittest
from pathlib import Path

from summarize import summarize


class GpuScopeTest(unittest.TestCase):
    def test_baselines_are_ordered_by_round_and_show_dispersion(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "runtime.json").write_text(json.dumps([
                {"mode": "python", "sample": sample, "gpu_baseline_mib": baseline,
                 "inference_peak_gpu_mib": peak}
                for sample, baseline, peak in [(2, 1790, 4565), (0, 1874, 4627), (1, 1815, 4590)]
            ]))
            summarize(out)
            rows = json.loads((out / "rows.json").read_text())
        baseline = next(row for row in rows if "GPU 基準" in row["metric"])
        self.assertEqual(baseline["python"], "1874／1815／1790（1790–1874，極差 84）")
        peak = next(row for row in rows if "推論峰值 GPU" in row["metric"])
        self.assertIn("含背景用量", peak["metric"])
        self.assertIn("4565–4627", peak["python"])
