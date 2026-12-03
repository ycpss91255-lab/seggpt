import unittest

from diagnose import compare_rows


class DiagnosticTests(unittest.TestCase):
    def test_reports_baseline_failures_and_new_regressions(self):
        result = compare_rows(
            {"a": .9999, "b": .998, "c": 1},
            {"a": .842791, "b": .997, "c": 1},
        )
        self.assertEqual(result["control_failures"], ["b"])
        self.assertEqual(result["new_failures"], ["a"])
        self.assertEqual(result["worst_case"], "a")
