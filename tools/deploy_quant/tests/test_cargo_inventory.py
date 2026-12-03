import unittest

from counts import normalize_cargo_tree


class CargoInventoryTest(unittest.TestCase):
    def test_normalizes_workspace_paths_without_discarding_git_sources(self):
        self.assertEqual(
            normalize_cargo_tree("app v0.1.0 (/ws/.cache/i44-source.X/rust/seggpt_rs)\n"
                                 "lib v1.2.3 (https://example.invalid/lib#abc)\n"),
            "app v0.1.0\nlib v1.2.3 (https://example.invalid/lib#abc)\n",
        )
