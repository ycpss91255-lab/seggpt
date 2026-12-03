import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import deployment


class DeploymentTest(unittest.TestCase):
    def test_production_defaults_use_original_sampling_boundary(self):
        with TemporaryDirectory() as folder:
            checkout = Path(folder) / "checkout"
            with (
                patch.object(sys, "argv", ["deployment", "--samples", "1"]),
                patch.object(deployment, "CHECKOUT", checkout),
                patch.object(deployment, "output", return_value=folder),
                patch.object(deployment, "check_gpu", return_value="空閒"),
                patch.object(deployment, "run", return_value={"idle_rss_bytes": 1024}) as run,
            ):
                deployment.main()

            self.assertEqual([call.args[2] for call in run.call_args_list], [
                "python", "rust-cuda", "rust-tensorrt-prebuilt",
            ])
            for call in run.call_args_list:
                self.assertNotIn("snapshot_rss", call.kwargs)
                self.assertIn("bike-packing-n1", call.args[4])
                self.assertFalse(any("SEGGPT_MEMORY_EXPERIMENT" in item for item in call.args[4]))
            report = Path(folder) / "output/i54/deployment/runtime.json"
            self.assertEqual(len(json.loads(report.read_text())), 3)
