"""從現有 Python 服務產生 #39 對照資料。"""
import argparse
from pathlib import Path

import numpy as np

import torch_model  # 先初始化 spike 容器的模型相依項目
from common import CHECKOUT, OUTPUT, cases, load, write_json, write_png
from export_onnx import Inference, SIDE, export_graph
from torch_ref import configure_reference_precision
from seggpt.runtime.services.seggpt_service import (
    _check_class_id,
    _convert_mask_by_class,
    _convert_mask_to_color_by_class,
    _define_colors_per_location_mean_sep,
)


def fixture():
    masks = np.array([
        [[1, 1, 1], [0, 0, 0]],
        [[0, 1, 0], [0, 0, 0]],
        [[1, 1, 1], [1, 1, 1]],
        [[0, 0, 1], [0, 0, 0]],
    ], dtype=np.uint8)
    ids = np.array([0, 1, -7, 1])
    classes, _ = _check_class_id([masks], [ids])
    palette = _define_colors_per_location_mean_sep(classes)
    tie_masks = np.array([[[1, 1, 0]], [[0, 1, 1]]], dtype=np.uint8)
    tie_ids = np.array([0, 1])
    prediction = np.array([[255, 255, 127], [0, 0, 0],
                           [255, 255, 255], [255, 255, 128]], dtype=np.uint8)
    nearest = np.abs(prediction[:, None, :] - palette[None, :classes, :]).sum(-1).argmin(-1)
    return {
        "masks": masks.tolist(),
        "ids": ids.tolist(),
        "palette": palette.tolist(),
        "instance": _convert_mask_by_class(masks, ids, classes).tolist(),
        "semantic": _convert_mask_to_color_by_class(masks, palette, ids).tolist(),
        "equal_area_overlap": {
            "masks": tie_masks.tolist(),
            "ids": tie_ids.tolist(),
            "semantic": _convert_mask_to_color_by_class(tie_masks, palette, tie_ids).tolist(),
        },
        "prediction": prediction.tolist(),
        "argmin": [(nearest == i).tolist() for i in range(classes)],
        "class_ids": list(range(classes)),
    }


def reference():
    backend = torch_model.backend()
    configure_reference_precision("fp32")
    entries = cases()
    pair = next(case for case in entries if len(case["refs"]) == 2)
    for n in (3, 4, 8):
        extra = {**pair, "id": f"sweep-n{n}", "multiclass": True,
                 "refs": [pair["refs"][i % 2] for i in range(n)]}
        if n == 3:
            extra["class_id"] = [[0, 2, -7] for _ in range(n)]
        entries.append(extra)
    for case in entries:
        target, refs, masks = load(case)
        ids = case.get("class_id")
        for mode in ("instance", "semantic"):
            prompts = masks
            if ids is not None:
                prompts = [np.stack((mask > 0, mask == 0, np.ones_like(mask, dtype=bool)))
                           for mask in masks]
            elif mode == "semantic" or case.get("multiclass"):
                prompts = [np.stack((mask > 0, mask == 0)) for mask in masks]
            result = backend.infer(
                target, refs, prompts, mode=mode,
                class_id=[np.asarray(row) for row in ids] if ids is not None else None,
            )
            output = OUTPUT / "i39" / "torch" / mode / case["id"]
            for cid, mask in zip(result["class_id"], result["mask"]):
                write_png(output / f"{cid}.png", mask.astype(np.uint8) * 255)
    write_json(OUTPUT / "i39" / "cases.json", entries)


def model_fixture(model, n, mode):
    graph = Inference(model, n).eval()
    if mode == "semantic":
        graph.seg_type.zero_()
    return graph


def export_fixture(n, mode):
    torch = torch_model.torch
    torch.set_num_threads(4)
    graph = model_fixture(torch_model.backend().service._predictor.model.cpu(), n, mode)
    shape = (n, 3, 2 * SIDE, SIDE)
    directory = OUTPUT / "i39" / "models"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{mode}_n{n}.onnx"
    temporary = path.with_suffix(".partial.onnx")
    export_graph(graph, (torch.zeros(shape), torch.zeros(shape)), temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--reference", action="store_true")
    action.add_argument("--model", choices=("instance", "semantic"))
    parser.add_argument("--n", type=int)
    parser.add_argument("--fixture", type=Path,
                        default=CHECKOUT / "rust/seggpt_rs/tests/fixtures/api.json")
    args = parser.parse_args()
    if args.reference:
        reference()
    elif args.model:
        if args.n is None or args.n < 1:
            parser.error("--model 需要正整數 --n")
        export_fixture(args.n, args.model)
    else:
        write_json(args.fixture, fixture())


if __name__ == "__main__":
    main()
