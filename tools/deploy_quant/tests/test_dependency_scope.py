import json
import tempfile
import unittest
from pathlib import Path

from summarize import summarize


class DependencyScopeTest(unittest.TestCase):
    def test_counts_report_different_populations(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "pip-list.json").write_text('[{"name":"conda","version":"1"}]')
            (out / "cargo-tree.txt").write_text("app v1.0\nlib v2.0\n")
            summarize(out)
            row = json.loads((out / "rows.json").read_text())[1]
        self.assertIn("不可直接比值", row["metric"])
        self.assertIn("1 個 pip 可見套件（含 Conda 工具）", row["python"])
        self.assertIn("2 個唯一 normal crate（含本體）", row["rust"])
        self.assertIn("不含系統套件與原生函式庫", row["metric"])
