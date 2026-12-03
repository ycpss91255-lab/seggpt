import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import baseline


class BaselineTest(unittest.TestCase):
    def test_resume_preserves_complete_round_on_gpu_contention(self):
        modes = ("python", "python-ort-cuda", "cuda", "tensorrt-empty", "tensorrt-cached")
        complete = [{"mode": mode, "sample": 0, "idle_rss_bytes": 42} for mode in modes]
        partial = [{"mode": "python", "sample": 1, "error": "舊量測失敗"}]
        with TemporaryDirectory() as folder:
            workspace = Path(folder)
            checkout = workspace / "checkout"
            artifacts = workspace / "output/i54"
            artifacts.mkdir(parents=True)
            result = artifacts / "baseline.json"
            result.write_text(json.dumps(complete + partial))

            with (
                patch.object(sys, "argv", ["baseline", "--samples", "2", "--resume"]),
                patch.object(baseline, "CHECKOUT", checkout),
                patch.object(baseline, "output", return_value=folder),
                patch.object(baseline, "check_gpu", side_effect=["空閒", "空閒", SystemExit("GPU 已被使用")]),
                patch.object(baseline, "run", return_value={"idle_rss_bytes": 43}) as run,
            ):
                with self.assertRaisesRegex(SystemExit, "GPU 已被使用"):
                    baseline.main()

            run.assert_called_once()
            self.assertEqual(run.call_args.args[2:4], ("python", 1))
            self.assertEqual(json.loads(result.read_text()), complete + [
                {"mode": "python", "sample": 1, "case": "bike-packing-n1", "idle_rss_bytes": 43},
            ])

    def test_resume_rejects_a_different_case(self):
        with TemporaryDirectory() as folder:
            workspace = Path(folder)
            artifacts = workspace / "output/i54"
            artifacts.mkdir(parents=True)
            result = artifacts / "baseline.json"
            original = [{"mode": "python", "sample": 0, "case": "bike-packing-n1"}]
            result.write_text(json.dumps(original))
            with (
                patch.object(sys, "argv", ["baseline", "--resume", "--case", "other-case"]),
                patch.object(baseline, "CHECKOUT", workspace / "checkout"),
                patch.object(baseline, "output", return_value=folder),
                patch.object(baseline, "check_gpu", side_effect=SystemExit("不應開始量測")) as check,
            ):
                with self.assertRaisesRegex(SystemExit, "案例與既有量測不同"):
                    baseline.main()
            check.assert_not_called()
            self.assertEqual(json.loads(result.read_text()), original)

    def test_python_ort_pair_uses_same_image_and_only_changes_trim(self):
        with TemporaryDirectory() as folder:
            workspace = Path(folder)
            with (
                patch.object(sys, "argv", ["baseline", "--python-ort-pair", "--samples", "2"]),
                patch.object(baseline, "CHECKOUT", workspace / "checkout"),
                patch.object(baseline, "output", return_value=folder),
                patch.object(baseline, "check_gpu", return_value="空閒") as check,
                patch.object(baseline, "run", return_value={"idle_rss_bytes": 42}) as run,
                patch("sys.stderr"),
            ):
                try:
                    baseline.main()
                except SystemExit as error:
                    self.assertEqual(error.code, 0, "配對對照應可由基線入口執行")

            calls = [call.args for call in run.call_args_list]
            self.assertEqual([(call[2], call[3]) for call in calls], [
                ("python-ort-cuda", 0), ("python-ort-cuda-trim", 0),
                ("python-ort-cuda-trim", 1), ("python-ort-cuda", 1),
            ])
            self.assertEqual(calls[0][4] + ("--malloc-trim",), calls[1][4])
            self.assertIn("seggpt-rust-spike:local", calls[0][4])
            self.assertEqual(check.call_count, 5)
            artifacts = workspace / "output/i54/python-ort-pair"
            self.assertEqual(len(json.loads((artifacts / "baseline.json").read_text())), 4)

    def test_full_round_measures_cached_trt_after_engine_creation(self):
        with TemporaryDirectory() as folder:
            workspace = Path(folder)
            modes = []

            def measure(_out, _workspace, mode, _sample, arguments, **_kwargs):
                modes.append(mode)
                if mode == "tensorrt-empty":
                    cache = workspace / arguments[-1].removeprefix("/ws/")
                    cache.mkdir()
                    (cache / "test.engine").touch()
                return {"idle_rss_bytes": 42}

            with (
                patch.object(sys, "argv", ["baseline", "--samples", "1"]),
                patch.object(baseline, "CHECKOUT", workspace / "checkout"),
                patch.object(baseline, "output", return_value=folder),
                patch.object(baseline, "check_gpu", return_value="空閒"),
                patch.object(baseline, "run", side_effect=measure),
            ):
                baseline.main()

            self.assertEqual(modes, [
                "python", "python-ort-cuda", "cuda", "tensorrt-empty", "tensorrt-cached",
            ])
