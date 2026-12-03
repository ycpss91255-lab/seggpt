import unittest

from counts import advisories, crate_count, geiger_counts, pip_count


class CountsTest(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(pip_count('[{"name":"a","version":"1"}]'), 1)
        self.assertEqual(crate_count("a@1\nb@1\nb@2\nb@1\n"), 3)

    def test_advisories(self):
        self.assertEqual(
            advisories([
                {"id": "GHSA-a", "aliases": ["CVE-2025-1"]},
                {"id": "CVE-2025-1", "severity": "high"},
                {"id": "RUSTSEC-1"},
            ]),
            {"cves": 1, "advisories": 2, "severity": {"high": 1, "unknown": 1}},
        )

    def test_geiger(self):
        self.assertEqual(
            geiger_counts({"packages": [{"unsafety": {"used": {
                "functions": {"unsafe_": 2, "safe": 3},
                "exprs": {"unsafe_": 4, "safe": 5},
            }}}]}),
            {"functions": 2, "exprs": 4},
        )
