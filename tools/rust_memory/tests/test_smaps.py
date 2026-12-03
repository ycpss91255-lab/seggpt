from pathlib import Path
import unittest

from smaps import classify, rollup_rss


class SmapsTest(unittest.TestCase):
    def test_fixed_snapshot(self):
        sample = Path(__file__).with_name("sample.smaps").read_text()
        result = classify(sample)
        self.assertEqual(result, {
            "rss_bytes": 64 * 1024,
            "anonymous_bytes": 24 * 1024,
            "library_bytes": 16 * 1024,
            "model_bytes": 20 * 1024,
            "other_bytes": 4 * 1024,
            "libraries": {"/opt/runtime libs/libort.so.1": 16 * 1024},
        })

    def test_rollup_reads_only_rss(self):
        self.assertEqual(rollup_rss("Rss: 64 kB\nPss: 21 kB\n"), 65536)
        with self.assertRaises(ValueError):
            rollup_rss("Pss: 21 kB\n")
