"""從現有 Python 服務產生 #39 對照資料。"""
import argparse
from pathlib import Path

import numpy as np

import torch_model  # 先初始化 spike 容器的模型相依項目
from common import CHECKOUT, OUTPUT, cases, load, write_json, write_png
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
    prediction = np.array([[255, 255, 127], [0, 0, 0],
                           [255, 255, 255], [255, 255, 128]], dtype=np.uint8)
    nearest = np.abs(prediction[:, None, :] - palette[None, :classes, :]).sum(-1).argmin(-1)
    return {
        "masks": masks.tolist(),
        "ids": ids.tolist(),
        "palette": palette.tolist(),
        "instance": _convert_mask_by_class(masks, ids, classes).tolist(),
        "semantic": _convert_mask_to_color_by_class(masks, palette, ids).tolist(),
        "prediction": prediction.tolist(),
        "argmin": [(nearest == i).tolist() for i in range(classes)],
        "class_ids": list(range(classes)),
    }


def reference():
    backend = torch_model.backend()
    for case in cases():
        target, refs, masks = load(case)
        for mode in ("instance", "semantic"):
            prompts = masks
            if mode == "semantic":
                # 明確提供背景類別，使 semantic 比對能辨別前景與背景。
                prompts = [np.stack((mask > 0, mask == 0)) for mask in masks]
            result = backend.infer(target, refs, prompts, mode=mode)
            output = OUTPUT / "i39" / "torch" / mode / case["id"]
            for cid, mask in zip(result["class_id"], result["mask"]):
                write_png(output / f"{cid}.png", mask.astype(np.uint8) * 255)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--fixture", type=Path,
                        default=CHECKOUT / "rust/seggpt_rs/tests/fixtures/api.json")
    args = parser.parse_args()
    if args.reference:
        reference()
    else:
        write_json(args.fixture, fixture())


if __name__ == "__main__":
    main()
