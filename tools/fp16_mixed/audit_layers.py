"""以 inspector 的 ONNX metadata 核對指定算子與實際 tensor 邊界。"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from inspect_engine import layer_precision, tensor_precisions


def audit(layers, intended):
    entries = []
    by_source = defaultdict(list)
    for index, layer in enumerate(layers):
        if isinstance(layer, str):
            layer = {"Name": layer}
        sources = sorted(set(re.findall(r"\[ONNX Layer: ([^\]]+)\]", layer.get("Metadata", ""))))
        entry = {
            "name": layer.get("Name"),
            "classification": layer_precision(layer),
            "boundary_precisions": sorted(tensor_precisions(layer)),
            "onnx_nodes": sources,
        }
        entries.append(entry)
        for source in sources:
            by_source[source].append(index)

    nodes = {}
    for name in intended:
        indices = by_source[name]
        precisions = {precision for index in indices
                      for precision in entries[index]["boundary_precisions"]}
        if "fp16" in precisions:
            status = "has_fp16_boundary"
        elif precisions:
            status = "fp32_boundary_only"
        elif indices:
            status = "no_typed_boundary"
        else:
            status = "unmapped"
        nodes[name] = {"status": status, "layers": indices}

    boundary = Counter(tuple(entry["boundary_precisions"]) for entry in entries)
    statuses = Counter(node["status"] for node in nodes.values())
    return {
        "boundary_counts": {
            "fp16": boundary[("fp16",)],
            "fp32": boundary[("fp32",)],
            "mixed": boundary[("fp16", "fp32")],
            "unknown": boundary[()],
        },
        "node_counts": {status: statuses[status] for status in
                        ("has_fp16_boundary", "fp32_boundary_only", "no_typed_boundary", "unmapped")},
        "nodes": nodes,
        "layers": entries,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("n", type=int, choices=(1, 2))
    args = parser.parse_args()
    info = json.loads((args.directory / f"layer-info-n{args.n}.json").read_text())
    manifest = args.directory / f"build-n{args.n}.json"
    intended = json.loads(manifest.read_text())["fp16_nodes"] if manifest.exists() else []
    reports = [
        {"engine": item["engine"], **audit(item["inspector"]["Layers"], intended)}
        for item in info["engines"]
    ]
    destination = args.directory / f"layer-audit-n{args.n}.json"
    destination.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
