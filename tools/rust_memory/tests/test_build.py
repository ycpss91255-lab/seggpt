from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory
import unittest


CHECKOUT = Path(__file__).resolve().parents[3]


class BuildTest(unittest.TestCase):
    def test_worker_staging_preserves_existing_runtime_entrypoint(self):
        with TemporaryDirectory() as folder:
            workspace = Path(folder)
            (workspace / "data/testset").mkdir(parents=True)
            docker = workspace / "docker"
            docker.write_text("#!/bin/sh\nexit 0\n")
            docker.chmod(0o755)
            result = subprocess.run(
                ["bash", "tools/rust_memory/build.sh"],
                cwd=CHECKOUT,
                env={**os.environ, "SEGGPT_WORKSPACE": folder,
                     "PATH": f"{folder}:{os.environ['PATH']}"},
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            bins = next(workspace.glob(".cache/i54/experiment.*/seggpt_rs/src/bin"))
            self.assertTrue((bins / "seggpt-infer.rs").is_file())
            self.assertTrue((bins / "rust_memory.rs").is_file())
