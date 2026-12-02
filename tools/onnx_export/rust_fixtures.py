"""以 OpenCV 和 PyTorch 產生 Rust 單元測試的固定輸入與預期結果。"""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn.functional import interpolate


def fixture():
    rng = np.random.default_rng(36)
    linear = []
    for width, height, out_width, out_height in [(3, 2, 16, 7), (37, 13, 16, 8), (32, 16, 16, 8)]:
        pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        expected = cv2.resize(pixels, (out_width, out_height), interpolation=cv2.INTER_LINEAR)
        linear.append(dict(width=width, height=height, out_width=out_width,
                           out_height=out_height, pixels=pixels.ravel().tolist(),
                           expected=expected.ravel().tolist()))
    mask = np.array([[0, 1, 5, 0, 2], [4, 0, 0, 5, 0], [0, 3, 0, 1, 0]], dtype=np.uint8)
    nearest = cv2.resize((mask > 0).astype(np.uint8) * 255, (8, 2), interpolation=cv2.INTER_NEAREST)
    target, *refs = rng.integers(0, 256, (3, 2, 2, 3), dtype=np.uint8)
    masks = (rng.integers(0, 2, (2, 2, 2), dtype=np.uint8) * 255)
    mean = np.array([.485, .456, .406], dtype=np.float32)
    std = np.array([.229, .224, .225], dtype=np.float32)

    def bits(pairs):
        stacked = np.stack(pairs).astype(np.float32)
        return (((stacked / 255 - mean) / std).transpose(0, 3, 1, 2)
                .view(np.uint32).ravel().tolist())

    images = bits([np.concatenate((ref, target)) for ref in refs])
    labels = bits([np.repeat(np.concatenate((mask, np.zeros_like(mask)))[..., None], 3, axis=-1)
                   for mask in masks])
    rgb = np.array([[[-1, 84.75], [85, 256]], [[0, 85], [85, 100.5]],
                    [[255, 86.75], [85, 0]]], dtype=np.float32)
    pred = (rgb / 255 - mean[:, None, None]) / std[:, None, None]
    truncated = np.clip((pred * std[:, None, None] + mean[:, None, None]) * 255,
                        0, 255).astype(np.uint8)
    enlarged = interpolate(torch.from_numpy(truncated[None]).float(), size=(7, 9), mode="nearest")
    return dict(linear=linear,
                nearest=dict(pixels=mask.ravel().tolist(), expected=nearest.ravel().tolist()),
                normalize=dict(target=target.ravel().tolist(), refs=[x.ravel().tolist() for x in refs],
                               masks=[x.ravel().tolist() for x in masks], images=images, labels=labels),
                postprocess=dict(pred=pred.view(np.uint32).ravel().tolist(),
                                 rgb=truncated.ravel().tolist(),
                                 mask=(enlarged.sum(1) > 255).to(torch.uint8).mul(255).flatten().tolist()))


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[2] / "rust/seggpt_rs/tests/fixtures/golden.json"
    output.write_text(json.dumps(fixture(), separators=(",", ":")) + "\n")
