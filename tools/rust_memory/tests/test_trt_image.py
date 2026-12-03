from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


COPY = Path(__file__).resolve().parents[3] / "rust/copy-trt-runtime.sh"
RUNTIME = {"libnvinfer.so.10", "libnvinfer_plugin.so.10", "libnvonnxparser.so.10"}
LINUX = {"libnvinfer_builder_resource_sm120.so.10.16.1",
         "libnvinfer_builder_resource_ptx.so.10.16.1",
         "libnvinfer_builder_resource_sm86.so.10.16.1"}
WINDOWS = {"libnvinfer_builder_resource_win_sm120.so.10.16.1",
           "libnvinfer_builder_resource_win_ptx.so.10.16.1"}


class TensorRTImageTest(unittest.TestCase):
    def test_linux_and_prebuilt_select_distinct_runtime_closures(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source"
            source.mkdir()
            for name in RUNTIME | LINUX | WINDOWS | {"README.txt"}:
                (source / name).write_text(name)

            for resources, expected in (("linux", RUNTIME | LINUX), ("prebuilt", RUNTIME)):
                with self.subTest(resources=resources):
                    dest = root / resources
                    subprocess.run(["bash", str(COPY), str(source), str(dest), resources], check=True)
                    self.assertEqual({path.name for path in dest.iterdir()}, expected)

    def test_official_native_stage_selects_trt_resources(self):
        rust = COPY.parent
        dockerfile = (rust / "Dockerfile").read_text()
        native = dockerfile.split(" AS native\n", 1)[1].split("\nFROM ", 1)[0]
        self.assertIn("ARG TRT_BUILDER_RESOURCES=linux", native)
        self.assertIn(' /native/trt "$TRT_BUILDER_RESOURCES"', native)
        self.assertIn("!copy-trt-runtime.sh", (rust / ".dockerignore").read_text())
