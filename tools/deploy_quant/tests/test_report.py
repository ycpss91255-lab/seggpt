import unittest

from report import markdown


class ReportTest(unittest.TestCase):
    def test_markdown(self):
        self.assertEqual(
            markdown([{"metric": "套件", "python": 2, "rust": 0,
                       "command": "just inventory", "artifact": "counts.json"}]),
            "| 指標 | Python | Rust | 指令 | 產物 |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| 套件 | 2 | 0 | just inventory | counts.json |\n",
        )
