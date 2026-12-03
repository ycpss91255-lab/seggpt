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
