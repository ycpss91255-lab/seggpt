import sys
import unittest

from measure import measure


class MeasureTest(unittest.TestCase):
    def test_event_boundaries(self):
        worker = """
import sys
import time
print('IDLE', flush=True)
assert sys.stdin.readline().strip() == 'RUN'
print('INFER', flush=True)
time.sleep(0.08)
print('DONE', flush=True)
assert sys.stdin.readline().strip() == 'EXIT'
time.sleep(0.3)
"""
        result = measure([sys.executable, "-c", worker], timeout=3)
        self.assertGreaterEqual(result["first_inference_seconds"], 0.08)
        self.assertGreaterEqual(result["inference_seconds"], 0.08)
        self.assertLess(result["first_inference_seconds"], result["process_seconds"])
        self.assertGreater(result["idle_rss_bytes"], 0)
        self.assertGreater(result["inference_peak_rss_bytes"], 0)
