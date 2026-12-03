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
        self.assertEqual(trt[1]["trt_engine_cache_path"], "engines")
        self.assertEqual(cuda, ("CUDAExecutionProvider", {"use_tf32": "0"}))

    def test_existing_context_is_replaced_by_fresh_export(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock

        from prebuild import export_context

        with TemporaryDirectory() as folder:
            context = Path(folder)
            actual = context / "seggpt_n1.onnx"
            actual.write_text("原有結果")
            def create_session(model, *, sess_options, providers):
                pending = Path(providers[0][1]["trt_ep_context_file_path"])
                self.assertEqual(pending.parent, context)
                self.assertFalse(pending.exists())
                pending.write_text("新結果")
                return Mock(get_providers=Mock(return_value=["TensorrtExecutionProvider"]))

            export_context(context / "models", context, 1, create_session, None)
            self.assertEqual(actual.read_text(), "新結果")
