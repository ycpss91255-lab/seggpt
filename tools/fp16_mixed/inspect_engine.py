"""輸出 engine 的實際 layer 描述與可判定的張量精度。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re


def tensor_precisions(layer):
    kinds = set()
    for tensor in (*layer.get("Inputs", []), *layer.get("Outputs", [])):
        value = tensor.get("Format/Datatype", "")
        if re.search(r"\b(?:half|fp16|float16)\b", value, re.I):
            kinds.add("fp16")
        if re.search(r"\b(?:float|fp32|float32)\b", value, re.I):
            kinds.add("fp32")
    return kinds


def layer_precision(layer):
    if isinstance(layer, str):
        return "unknown"
    descriptor = " ".join(str(layer.get(key, "")) for key in
                          ("Name", "LayerType", "ParameterType"))
    if re.search(r"ForeignNode|Myelin|kgen|fused_kernels|\bfusion\b", descriptor, re.I):
        return "fused"
    kinds = tensor_precisions(layer)
    if len(kinds) == 2:
        return "mixed"
    return next(iter(kinds), "unknown")


def summarize_layers(layers):
    counts = Counter(map(layer_precision, layers))
    return {name: counts[name] for name in ("fp16", "fp32", "mixed", "fused", "unknown")}


def main():
    import tensorrt_bindings as trt

    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("n", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plans = sorted(args.directory.glob(f"seggpt_n{args.n}*.engine"))
    if not plans:
        raise RuntimeError(f"找不到 N={args.n} 的 TensorRT engine")

    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    runtime = trt.Runtime(logger)
    reports = []
    for plan in plans:
        engine = runtime.deserialize_cuda_engine(plan.read_bytes())
        if engine is None:
            raise RuntimeError(f"無法載入 {plan}")
        inspector = engine.create_engine_inspector()
        raw = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
        layers = raw["Layers"]
        reports.append({
            "engine": plan.name,
            "profiling_verbosity": str(engine.profiling_verbosity),
            "counts": summarize_layers(layers),
            "bindings": {name: str(engine.get_tensor_dtype(name))
                         for name in (engine.get_tensor_name(i) for i in range(engine.num_io_tensors))},
            "inspector": raw,
        })
        del inspector, engine
    total = Counter()
    for report in reports:
        total.update(report["counts"])
    args.output.write_text(json.dumps({"counts": dict(total), "engines": reports},
                                      ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
