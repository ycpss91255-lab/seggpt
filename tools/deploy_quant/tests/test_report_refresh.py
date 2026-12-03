import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


class ReportRefreshTest(unittest.TestCase):
    def test_recipe_refreshes_rows_after_inventory_changes(self):
        repo = Path(__file__).resolve().parents[3]
        justfile = os.environ.get("DEPLOY_QUANT_TEST_JUSTFILE", str(repo / "justfile"))
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder)
            out = workspace / "output/i44"
            out.mkdir(parents=True)
            (workspace / "data/testset").mkdir(parents=True)
            old = {"metric": "舊資料", "python": "舊值", "rust": "舊值",
                   "command": "—", "artifact": "—"}
            (out / "rows.json").write_text(json.dumps([old]))
            (out / "python-image.json").write_text('[{"Size": 8750000000}]')
            subprocess.run(
                ["just", "--justfile", justfile, "--working-directory", str(repo),
                 "deploy-quant-report"],
                env={**os.environ, "SEGGPT_WORKSPACE": str(workspace)},
                check=True, capture_output=True, text=True,
            )
            summary = (out / "summary.md").read_text()
        self.assertIn("8.750 GB", summary)
        self.assertNotIn("舊資料", summary)
