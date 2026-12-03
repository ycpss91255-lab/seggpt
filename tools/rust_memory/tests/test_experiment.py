import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import experiment


class ExperimentTest(unittest.TestCase):
    def test_provider_and_allocator_reach_rss_and_case_workers(self):
        with TemporaryDirectory() as folder:
            workspace = Path(folder)
            with (
                patch.object(sys, "argv", [
                    "experiment", "test", "--samples", "1", "--memory", "external-direct",
                    "--ep", "tensorrt-only", "--image", "seggpt-i54-no-cuda-provider:local",
                    "--ld-preload", "libjemalloc.so.2", "--engine-cache", "/ws/.cache/i54/engine",
                ]),
                patch.object(experiment, "CHECKOUT", workspace / "checkout"),
                patch.object(experiment, "output", return_value=folder),
                patch.object(experiment, "check_gpu", return_value="空閒") as check,
                patch.object(experiment, "run", return_value={"idle_rss_bytes": 42}) as run,
                patch.object(experiment.subprocess, "run") as cases,
            ):
                experiment.main()

            rss_command = run.call_args.args[4]
            cases_command = cases.call_args.args[0]
            for command in (rss_command, cases_command):
                for argument in (
                    "SEGGPT_MEMORY_EXPERIMENT=external-direct", "LD_PRELOAD=libjemalloc.so.2",
                    "tensorrt-only", "seggpt-i54-no-cuda-provider:local", "/ws/.cache/i54/engine",
                ):
                    self.assertIn(argument, command)
            self.assertEqual(check.call_count, 2)
            report = workspace / "output/i54/test/rss.json"
            self.assertEqual(json.loads(report.read_text())[0]["idle_rss_bytes"], 42)

    def test_failed_rss_sample_is_reported_after_case_execution(self):
        with TemporaryDirectory() as folder:
            with (
                patch.object(sys, "argv", ["experiment", "test", "--samples", "1"]),
                patch.object(experiment, "CHECKOUT", Path(folder) / "checkout"),
                patch.object(experiment, "output", return_value=folder),
                patch.object(experiment, "check_gpu", return_value="空閒"),
                patch.object(experiment, "run", return_value={"error": "程序提前結束"}),
                patch.object(experiment.subprocess, "run") as cases,
            ):
                with self.assertRaisesRegex(SystemExit, "部分 RSS 取樣失敗"):
                    experiment.main()

            cases.assert_called_once()
            report = Path(folder) / "output/i54/test/rss.json"
            self.assertEqual(json.loads(report.read_text())[0]["error"], "程序提前結束")
