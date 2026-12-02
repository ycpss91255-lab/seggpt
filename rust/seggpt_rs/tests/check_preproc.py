"""對 DAVIS 與 hmbb 的 Rust 前處理 dump 逐位元比對。"""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

SIDE = 448
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


def rgb(path):
    image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)


def mask(path):
    image = (cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8) * 255
    return cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST)


def compare(path, expected):
    actual = np.fromfile(path, dtype=expected.dtype)
    expected = expected.ravel()
    if actual.shape != expected.shape:
        raise AssertionError(f"{path}: {actual.shape} != {expected.shape}")
    count = np.count_nonzero(actual != expected)
    if count:
        raise AssertionError(f"{path}: {count} / {expected.size} 個元素位元不一致")


def normalized(array):
    return ((array.astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2).view("<u4")


def main():
    data = Path("/ws/data/testset")
    cases = json.loads((data / "cases.json").read_text())
    assert len(cases) == 36 and any("hmbb" in case["id"] for case in cases)
    with TemporaryDirectory(dir="/ws/.cache") as out:
        subprocess.run([sys.argv[1], "--dump-preproc", "--output", out], check=True)
        for case in cases:
            path = Path(out) / case["id"]
            target = rgb(data / case["target"])
            refs = [rgb(data / ref["image"]) for ref in case["refs"]]
            masks = [mask(data / ref["mask"]) for ref in case["refs"]]
            compare(path / "target.rgb", target)
            for i, (ref, label) in enumerate(zip(refs, masks)):
                compare(path / f"ref-{i}.rgb", ref)
                compare(path / f"mask-{i}.u8", label)
            compare(path / "images.f32", normalized(np.stack([np.concatenate((ref, target)) for ref in refs])))
            paired = np.stack([np.concatenate((label, np.zeros_like(label))) for label in masks])
            compare(path / "masks.f32", normalized(np.repeat(paired[..., None], 3, axis=-1)))
    print(f"{len(cases)} 個案例的 uint8 與 f32 前處理逐位元一致")


if __name__ == "__main__":
    main()
