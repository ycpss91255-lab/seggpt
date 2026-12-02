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
    seed_cases = [(3, 2, 16, 7), (37, 13, 16, 8), (32, 16, 16, 8)]
    fuzz = np.random.default_rng(36043)
    shapes = [
        (int(fuzz.integers(1, 520)), int(fuzz.integers(1, 15)), width, int(fuzz.integers(2, 9)))
        for width in (16, 32, 448)
        for _ in range(4)
    ]
    for i, (width, height, out_width, out_height) in enumerate(seed_cases + shapes):
        generator = rng if i < len(seed_cases) else fuzz
        pixels = generator.integers(0, 256, (height, width, 3), dtype=np.uint8)
        expected = cv2.resize(pixels, (out_width, out_height), interpolation=cv2.INTER_LINEAR)
        linear.append(dict(width=width, height=height, out_width=out_width,
                           out_height=out_height, pixels=pixels.ravel().tolist(),
                           expected=expected.ravel().tolist()))
    mask = np.array([[0, 1, 5, 0, 2], [4, 0, 0, 5, 0], [0, 3, 0, 1, 0]], dtype=np.uint8)
    masks_and_sizes = [(mask, 8, 2)]
    for width, height, out_width, out_height in [(1, 4, 9, 3), (13, 5, 5, 8), (9, 11, 3, 4), (17, 7, 17, 7)]:
        pixels = fuzz.choice(np.array([0, 0, 1, 5, 255], dtype=np.uint8), (height, width))
        masks_and_sizes.append((pixels, out_width, out_height))
    nearest = []
    for pixels, out_width, out_height in masks_and_sizes:
        expected = cv2.resize((pixels > 0).astype(np.uint8) * 255, (out_width, out_height),
                              interpolation=cv2.INTER_NEAREST)
        height, width = pixels.shape
        nearest.append(dict(width=width, height=height, out_width=out_width,
                            out_height=out_height, pixels=pixels.ravel().tolist(),
                            expected=expected.ravel().tolist()))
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
    pred_torch = torch.from_numpy(pred)
    std_torch = torch.from_numpy(std[:, None, None])
    mean_torch = torch.from_numpy(mean[:, None, None])
    truncated = ((pred_torch * std_torch + mean_torch) * 255).clip(0, 255).byte()
    post_masks = {}
    for width, height in [(2, 2), (4, 4), (9, 7)]:
        resized = interpolate(truncated[None], size=(height, width), mode="nearest")
        post_masks[f"{width}x{height}"] = (resized.sum(1) > 255).byte().mul(255).flatten().tolist()
    return dict(metadata=dict(opencv_version=cv2.__version__,
                              opencv_build=cv2.getBuildInformation(),
                              opencv_cpu_features=cv2.getCPUFeaturesLine(),
                              torch_version=str(torch.__version__)),
                linear=linear, nearest=nearest,
                normalize=dict(target=target.ravel().tolist(), refs=[x.ravel().tolist() for x in refs],
                               masks=[x.ravel().tolist() for x in masks], images=images, labels=labels),
                postprocess=dict(pred=pred.view(np.uint32).ravel().tolist(),
                                 rgb=truncated.flatten().tolist(), masks=post_masks))


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[2] / "rust/seggpt_rs/tests/fixtures/golden.json"
    output.write_text(json.dumps(fixture(), separators=(",", ":")) + "\n")
