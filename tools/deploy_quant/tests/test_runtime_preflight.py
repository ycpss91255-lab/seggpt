import unittest
from unittest.mock import patch

import runtime


class RuntimePreflightTest(unittest.TestCase):
    @patch("runtime.output")
    def test_rejects_other_gpu_experiment_containers(self, output):
        for image in ["seggpt-i48-runtime:local", "seggpt-rust-spike:local"]:
            output.return_value = image
            with self.subTest(image=image), self.assertRaisesRegex(SystemExit, image):
                runtime.check_gpu_containers()
