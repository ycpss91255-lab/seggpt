import json
import tempfile
import unittest
from pathlib import Path

from summarize import summarize


class ImageScanTest(unittest.TestCase):
    def test_image_scan_reports_unique_cves_and_highest_observed_severity(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "trivy-python.json").write_text(json.dumps({"Results": [
                {"Class": "os-pkgs", "Vulnerabilities": [
                    {"VulnerabilityID": "CVE-2026-3456", "Severity": "LOW"},
                    {"VulnerabilityID": "CVE-2026-3456", "Severity": "HIGH"},
                    {"VulnerabilityID": "ADV-1", "Severity": "MEDIUM"},
                ]},
            ]}))
            summarize(out)
            rows = json.loads((out / "rows.json").read_text())
        row = next(row for row in rows if "Trivy" in row["metric"])
        self.assertIn("1 個 CVE、2 筆公告", row["python"])
        self.assertIn("high 1", row["python"])
        self.assertNotIn("low", row["python"])
        self.assertIn("os-pkgs", row["python"])
        self.assertEqual(row["rust"], "缺測")
