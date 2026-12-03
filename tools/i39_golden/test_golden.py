import unittest

from golden import fixture


class GoldenTest(unittest.TestCase):
    def test_python_reference(self):
        golden = fixture()
        self.assertEqual(golden["palette"][0], [255, 255, 255])
        self.assertEqual(golden["palette"][-1], [0, 0, 0])
        self.assertEqual(golden["instance"][0], [[255, 255, 255], [0, 0, 0]])
        self.assertEqual(golden["semantic"][0][1], golden["palette"][0])
        self.assertEqual(golden["argmin"], [[False, True, True, False],
                                          [True, False, False, True]])
        self.assertEqual(golden["class_ids"], [0, 1])

    def test_model_fixture_specializes_mode_and_prompt_count(self):
        from golden import model_fixture, torch_model

        torch = torch_model.torch
        graph = model_fixture(torch.nn.Identity(), 3, "semantic")
        self.assertEqual(graph.merge, 0)
        self.assertEqual(graph.seg_type.tolist(), [[0], [0], [0]])
        graph = model_fixture(torch.nn.Identity(), 1, "instance")
        self.assertEqual(graph.merge, -1)
        self.assertEqual(graph.seg_type.tolist(), [[1]])

    def test_reference_generates_three_prompts_and_two_classes_in_both_modes(self):
        from unittest.mock import patch

        import numpy as np

        from golden import reference

        mask = np.array([[255, 0]], dtype=np.uint8)
        case = {"id": "one", "refs": ["prompt"]}

        def load_case(entry):
            return None, entry["refs"], [mask] * len(entry["refs"])

        with (
            patch("golden.cases", return_value=[case]),
            patch("golden.load", side_effect=load_case),
            patch("golden.torch_model.backend") as create_backend,
            patch("golden.write_png") as write_png,
        ):
            backend = create_backend.return_value
            backend.infer.side_effect = lambda _, refs, masks, **kw: {
                "class_id": range(len(masks[0])) if masks[0].ndim == 3 else [0],
                "mask": masks[0] if masks[0].ndim == 3 else [masks[0] > 0],
            }
            reference()
            sweep = [call for call in backend.infer.call_args_list if len(call.args[1]) == 3]
            self.assertEqual([call.kwargs["mode"] for call in sweep], ["instance", "semantic"])
            for call in sweep:
                self.assertEqual(len(call.args[2]), 3)
                for prompt in call.args[2]:
                    np.testing.assert_array_equal(prompt, [[[True, False]], [[False, True]]])
            paths = [str(call.args[0]) for call in write_png.call_args_list]
            for mode in ("instance", "semantic"):
                for cid in (0, 1):
                    self.assertTrue(any(p.endswith(f"{mode}/sweep-n3/{cid}.png") for p in paths))

    def test_reference_disables_cudnn_tf32_before_reading_cases(self):
        from unittest.mock import patch

        from golden import reference, torch_model

        cudnn = torch_model.torch.backends.cudnn
        original = cudnn.allow_tf32
        marker = RuntimeError("已到達資料集讀取階段")

        def check_precision():
            self.assertFalse(cudnn.allow_tf32)
            raise marker

        try:
            cudnn.allow_tf32 = True
            with (
                patch("golden.torch_model.backend"),
                patch("golden.cases", side_effect=check_precision),
                self.assertRaisesRegex(RuntimeError, str(marker)),
            ):
                reference()
        finally:
            cudnn.allow_tf32 = original

    def test_equal_area_overlap_uses_later_class_at_shared_pixel(self):
        import numpy as np

        golden = fixture()
        tie = golden.get("equal_area_overlap")
        self.assertIsNotNone(tie)
        masks = np.asarray(tie["masks"], dtype=bool)
        self.assertEqual(masks[0].sum(), masks[1].sum())
        self.assertNotEqual(tie["ids"][0], tie["ids"][1])
        shared = masks[0] & masks[1]
        self.assertTrue(shared.any())
        result = np.asarray(tie["semantic"])
        for color in result[shared]:
            np.testing.assert_array_equal(color, golden["palette"][tie["ids"][1]])
