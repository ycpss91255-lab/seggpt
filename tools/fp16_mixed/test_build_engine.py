from pathlib import Path
import tempfile
import unittest

import onnx
from onnx import TensorProto as T, helper as h

from build_engine import insert_casts, save_context


class EngineGraphTests(unittest.TestCase):
    def test_cast_types_and_epcontext_binding(self):
        def value(name):
            return h.make_tensor_value_info(name, T.FLOAT, [2, 2])

        graph = h.make_graph([
            h.make_node("MatMul", ["x", "w"], ["y"], name="matmul"),
            h.make_node("Softmax", ["y"], ["z"]),
        ], "fixture", [value("x"), value("w")], [value("z")])
        self.assertEqual(insert_casts(graph, {"matmul"}), {"matmul"})
        model = h.make_model(graph)
        inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        onnx.checker.check_model(inferred)
        types = {item.name: item.type.tensor_type.elem_type
                 for item in inferred.graph.value_info}
        matmul = next(node for node in inferred.graph.node if node.name == "matmul")
        self.assertEqual([types[name] for name in (*matmul.input, *matmul.output)],
                         [T.FLOAT16] * 3)
        self.assertEqual(types["y"], T.FLOAT)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "context.onnx"
            save_context(path, path.with_name("fixture.engine"), graph.input, graph.output)
            node, = onnx.load(path).graph.node
            self.assertEqual((node.domain, node.op_type), ("com.microsoft", "EPContext"))
            self.assertEqual(list(node.input), ["x", "w"])
            self.assertEqual(list(node.output), ["z"])
            attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
            self.assertEqual(attrs["ep_cache_context"], b"fixture.engine")
