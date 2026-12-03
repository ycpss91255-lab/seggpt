from pathlib import Path
import unittest

from prebuild import providers_for


class PrebuildTest(unittest.TestCase):
    def test_context_and_engine_paths_share_parent_and_use_external_references(self):
        context = Path("/ws/.cache/i54/contexts")
        trt, cuda = providers_for(context, 2)
        self.assertEqual(trt[0], "TensorrtExecutionProvider")
        self.assertEqual(trt[1]["trt_engine_cache_enable"], "True")
        self.assertEqual(trt[1]["trt_dump_ep_context_model"], "True")
        self.assertEqual(trt[1]["trt_ep_context_embed_mode"], "0")
        self.assertEqual(trt[1]["trt_ep_context_file_path"], str(context / "seggpt_n2.onnx"))
        self.assertEqual(trt[1]["trt_engine_cache_path"], str(context / "engines"))
        self.assertEqual(cuda, ("CUDAExecutionProvider", {"use_tf32": "0"}))
