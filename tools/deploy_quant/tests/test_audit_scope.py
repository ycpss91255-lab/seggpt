import json
import tempfile
import unittest
from pathlib import Path

from summarize import audit_result


class AuditScopeTest(unittest.TestCase):
    def test_pypi_reports_excluded_packages_and_snapshot_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "pip-audit.json").write_text(json.dumps({"dependencies": [
                {"name": "torch", "skip_reason": "版本未收錄"},
                {"name": "conda", "skip_reason": "版本未收錄"},
                {"name": "other", "vulns": [{"id": "CVE-2026-3456"}]},
            ]}))
            result = audit_result(out, "pip-audit")
        self.assertIn("1/3 個 pip 可見套件", result)
        self.assertIn("跳過 2 個（conda、torch）", result)
        self.assertIn("無資料庫快照", result)
        self.assertIn("結果隨時間變動", result)

    def test_rustsec_zero_reports_lockfile_and_database_revision(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "cargo-audit.json").write_text(json.dumps({
                "vulnerabilities": {"list": []},
                "lockfile": {"dependency-count": 46},
                "database": {"last-commit": "abc123"},
            }))
            result = audit_result(out, "cargo-audit")
        self.assertIn("0 個 CVE", result)
        self.assertIn("46 筆 lockfile 依賴", result)
        self.assertIn("abc123", result)
        self.assertIn("僅語言層", result)
