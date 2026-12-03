import unittest

from summary import markdown, summarize


class SummaryTests(unittest.TestCase):
    def test_threshold_and_percentiles_by_prompt_count(self):
        rows = [
            {"n": 1, "agreement": 0.999, "end_to_end_ms": [1, 2, 3], "session_ms": [1, 2, 3]},
            {"n": 2, "agreement": 0.998, "end_to_end_ms": [20, 40], "session_ms": [10, 30]},
        ]
        result = summarize(rows, {1: 5.0, 2: 7.0})
        self.assertEqual((result["passed"], result["total"], result["minimum"]), (1, 2, 0.998))
        self.assertEqual(result["groups"][1]["end_to_end_ms"], (2, 1.2, 2.8))
        self.assertIn("| mixed | 2 | 0.998000 | 1/2 | 30.00 (22.00 / 38.00) | 20.00 (12.00 / 28.00) | 7.00 |",
                      markdown({"mixed": result}))
