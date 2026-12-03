import sys
import tempfile
from pathlib import Path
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


    def test_rss_breakdown_tracks_selected_samples(self):
        worker = """
print('IDLE', flush=True)
assert input() == 'RUN'
print('INFER', flush=True)
print('DONE', flush=True)
assert input() == 'EXIT'
"""
        def snapshot(pid):
            return {"pid": pid}

        result = measure([sys.executable, "-c", worker], timeout=3, snapshot_rss=snapshot)
        self.assertGreater(result["idle_smaps"]["pid"], 0)
        self.assertEqual(result["idle_smaps"], result["inference_peak_smaps"])


    def test_cold_start_uses_worker_pid_when_launcher_waits(self):
        worker = """
import os
import sys
from pathlib import Path
Path(sys.argv[1]).write_text(str(os.getpid()))
print('IDLE', flush=True)
assert input() == 'RUN'
print('INFER', flush=True)
print('DONE', flush=True)
assert input() == 'EXIT'
"""
        launcher = """
import subprocess
import sys
import time
time.sleep(0.5)
subprocess.run([sys.executable, "-c", sys.argv[1], sys.argv[2]], check=True)
"""
        with tempfile.TemporaryDirectory() as folder:
            pid_file = Path(folder) / "pid"
            result = measure(
                [sys.executable, "-c", launcher, worker, str(pid_file)],
                timeout=3,
                resolve_pid=lambda: int(pid_file.read_text()),
            )
        self.assertGreater(result["process_seconds"] - result["first_inference_seconds"], 0.4)
