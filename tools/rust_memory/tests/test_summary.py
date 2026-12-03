import unittest

from summarize import summarize


class SummaryTest(unittest.TestCase):
    def test_medians_keep_modes_separate_and_expose_errors(self):
        def sample(mode, rss):
            return {
                "mode": mode,
                "idle_rss_bytes": rss,
                "inference_peak_rss_bytes": rss * 2,
                "first_inference_seconds": rss / 10,
                "inference_seconds": rss / 20,
                "idle_smaps": {"anonymous_bytes": rss, "libraries": {"/lib.so": rss}},
                "inference_peak_smaps": {"anonymous_bytes": rss * 2, "libraries": {}},
            }

        result = summarize([
            sample("cuda", 10), sample("python", 80), sample("cuda", 40),
            {"mode": "cuda", "sample": 2, "error": "failed"},
        ])
        self.assertEqual(result["cuda"]["idle_rss_bytes"], 25)
        self.assertEqual(result["cuda"]["idle_smaps"]["libraries"], {"/lib.so": 25})
        self.assertEqual(result["cuda"]["errors"], [{"sample": 2, "error": "failed"}])
        self.assertEqual(result["python"]["inference_peak_rss_bytes"], 160)
