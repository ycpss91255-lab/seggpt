import json
import tempfile
import unittest
from pathlib import Path

from report import markdown
from summarize import summarize


class SlimBaselineTest(unittest.TestCase):
    def test_slim_artifacts_add_an_independent_column(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "python-slim-image.json").write_text('[{"Size": 2000000000}]')
            (out / "python-slim-pip-list.json").write_text('[{"name": "torch"}]')
            (out / "runtime-python-slim.json").write_text(json.dumps([
                {"mode": "python-slim", "sample": 0, "first_inference_seconds": 1.25},
            ]))
            summarize(out)
            document = markdown(json.loads((out / "rows.json").read_text()))
        self.assertIn("| Python 上游 Conda | 精簡 Python | Rust |", document)
        self.assertIn("2.000 GB", document)
        self.assertIn("1 個推論依賴", document)
        self.assertIn("1.25（n=1）", document)
