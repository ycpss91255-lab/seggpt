from pathlib import Path
import subprocess
import unittest


class BenchConfigTests(unittest.TestCase):
    def test_fixed_config_directory_and_gpu_evidence(self):
        runner = Path(__file__).with_name("bench.sh")
        result = subprocess.run(["bash", str(runner), "--plan", "attention-fp32",
                                 "/cache", "/out"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            "/cache/engines/attention-fp32", "/out/attention-fp32/nvidia-smi.log",
        ])
