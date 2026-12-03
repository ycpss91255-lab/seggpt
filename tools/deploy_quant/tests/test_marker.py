import tempfile
import unittest
from pathlib import Path

from marker import marker_created


class MarkerTest(unittest.TestCase):
    def test_new_marker_is_required(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "marker"
            self.assertFalse(marker_created(path, lambda: None))
            self.assertTrue(marker_created(path, lambda: path.write_text("marker")))
            with self.assertRaises(FileExistsError):
                marker_created(path, lambda: None)
