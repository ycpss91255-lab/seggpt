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

    def test_experiment_summary_reports_missing_cases_and_grouped_latency(self):
        from summarize import experiment_row

        rss = {
            "idle_rss_bytes": 512 * 2**20,
            "inference_peak_rss_bytes": 1152 * 2**20,
            "first_inference_seconds": 10,
            "errors": [],
        }
        acceptance = {
            "passed": 3, "total": 4, "cases": {
                "a": {"n": 1, "agreement": 1, "median_ms": {"session_ms": 100, "end_to_end_ms": 110}},
                "b": {"n": 1, "agreement": 0.9995, "median_ms": {"session_ms": 120, "end_to_end_ms": 130}},
                "c": {"n": 2, "agreement": 1, "median_ms": {"session_ms": 210, "end_to_end_ms": 220}},
                "d": {"error": "缺少結果"},
            },
        }
        result = experiment_row(rss, acceptance)
        self.assertEqual(result["idle_mib"], 512)
        self.assertEqual(result["peak_mib"], 1152)
        self.assertEqual(result["minimum_agreement"], 0.9995)
        self.assertEqual(result["missing_cases"], ["d"])
        self.assertEqual(result["latency_ms"][1], {"session_ms": 110, "end_to_end_ms": 120})
        self.assertEqual(result["latency_ms"][2], {"session_ms": 210, "end_to_end_ms": 220})
