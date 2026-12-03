import json
import tempfile
import unittest
from pathlib import Path

from summarize import summarize


class ImageScopeTest(unittest.TestCase):
    def test_size_labels_distinguish_the_baselines(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for name in ("python", "rust"):
                (out / f"{name}-image.json").write_text('[{"Size": 1000000000}]')
            summarize(out)
            row = json.loads((out / "rows.json").read_text())[0]
        self.assertIn("不對等", row["metric"])
        self.assertEqual(row["python"], "1.000 GB（上游 PyTorch／Conda）")
        self.assertEqual(row["rust"], "1.000 GB（Ubuntu／手選函式庫）")
