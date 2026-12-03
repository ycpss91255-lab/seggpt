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
