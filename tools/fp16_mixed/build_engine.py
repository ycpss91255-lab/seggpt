"""建置強型別 TRT 10 engine，並以 ORT EPContext 交給 Rust runner。"""
import argparse
import gc
from pathlib import Path
from time import perf_counter
import subprocess

import onnx
from onnx import TensorProto, helper

from precision import Policy, fp16_nodes, parse_policy


def insert_casts(graph, selected):
    nodes = []
    applied = set()
    for index, node in enumerate(graph.node):
        if node.name not in selected:
            nodes.append(node)
            continue

        applied.add(node.name)
        prefix = f"__fp16_mixed_{index}"
        inputs = []
        for slot, name in enumerate(node.input):
            if not name:
                inputs.append(name)
                continue
            target = f"{prefix}_input_{slot}"
            nodes.append(helper.make_node("Cast", [name], [target], to=TensorProto.FLOAT16))
            inputs.append(target)

        output, = node.output
        typed = onnx.NodeProto()
        typed.CopyFrom(node)
        typed.input[:] = inputs
        typed.output[0] = f"{prefix}_output"
        nodes.append(typed)
        nodes.append(helper.make_node("Cast", typed.output, [output], to=TensorProto.FLOAT))

    if applied != selected:
        raise ValueError(f"找不到 FP16 算子：{sorted(selected - applied)}")
    graph.ClearField("node")
    graph.node.extend(nodes)
    return applied


def save_context(path, engine_path, inputs, outputs):
    node = helper.make_node(
        "EPContext", [item.name for item in inputs], [item.name for item in outputs],
        name="TensorRT_FP16_Mixed", domain="com.microsoft", source="TensorrtExecutionProvider",
        ep_cache_context=engine_path.name, embed_mode=0, main_context=1,
    )
    graph = helper.make_graph([node], "seggpt_trt_context", inputs, outputs)
    model = helper.make_model(graph, ir_version=9, opset_imports=[
        helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1),
    ])
    onnx.save(model, path)


def load_graph(source, cache, n):
    if n == 1:
        return onnx.load(source)

    # 原始 N=2 圖在 ORT 可正確執行，但直接交給強型別 TensorRT
    # 時結果錯誤。先做 ORT 基本最佳化，保留標準 ONNX 運算。
    prepared = cache / "seggpt_n2-ort-basic.onnx"
    try:
        subprocess.run([
            "/opt/ort/bin/python", str(Path(__file__).with_name("prepare_graph.py")),
            str(source), str(prepared),
        ], check=True)
        return onnx.load(prepared)
    finally:
        prepared.unlink(missing_ok=True)


def main():
    import tensorrt_bindings as trt

    from common import OUTPUT, write_json

    parser = argparse.ArgumentParser()
    parser.add_argument("policy", type=parse_policy)
    parser.add_argument("n", type=int, choices=(1, 2))
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    basename = f"seggpt_n{args.n}"
    source = OUTPUT / "onnx" / f"{basename}.onnx"
    typed_path = args.cache / f"{basename}-typed.onnx"
    model = load_graph(source, args.cache, args.n)
    selected = fp16_nodes(model.graph.node, args.policy)
    if not selected and args.policy != Policy.STRONG_FP32:
        raise ValueError(f"{source} 找不到可切換為 FP16 的算子")
    inputs = list(model.graph.input)
    outputs = list(model.graph.output)
    applied = insert_casts(model.graph, selected)
    onnx.save(model, typed_path)
    del model
    gc.collect()

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    onnx_parser = trt.OnnxParser(network, logger)
    try:
        if not onnx_parser.parse_from_file(str(typed_path)):
            errors = [str(onnx_parser.get_error(i)) for i in range(onnx_parser.num_errors)]
            raise RuntimeError("\n".join(errors))
    finally:
        typed_path.unlink()

    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    start = perf_counter()
    engine = builder.build_serialized_network(network, config)
    elapsed = perf_counter() - start
    if engine is None:
        raise RuntimeError("TensorRT engine 建置失敗")
    engine_path = args.cache / f"{basename}.engine"
    with engine_path.open("wb") as stream:
        stream.write(engine)
    save_context(args.cache / f"{basename}.onnx", engine_path, inputs, outputs)
    write_json(args.output / f"build-n{args.n}.json", {
        "build_s": elapsed,
        "graph_preparation": "ort-basic" if args.n == 2 else "original",
        "fp16_nodes": sorted(applied),
        "engine": str(engine_path),
        "trt_version": trt.__version__,
    })
    print(f"{args.policy.value} N={args.n} 建置 {elapsed:.3f} s，FP16 算子 {len(selected)}")


if __name__ == "__main__":
    main()
