"""準備 hmbb PNG 輸入，並與 repo 的預期遮罩比對。"""

from pathlib import Path
import sys

from PIL import Image


def prepare(assets, output):
    for number in (1, 2, 3):
        name = f"hmbb_{number}"
        with Image.open(assets / "hmbb" / f"{name}.jpg") as image:
            image.convert("RGB").save(output / f"{name}.png")
        if number < 3:
            with Image.open(assets / "hmbb" / f"{name}_target.png") as mask:
                mask.convert("L").save(output / f"{name}_mask.png")


def check(assets, output):
    with Image.open(assets / "expected/output_hmbb_3.png") as expected:
        with Image.open(output / "mask.png") as mask:
            if mask.format != "PNG" or mask.mode != "L":
                raise SystemExit("預期輸出為單通道 PNG")
            if mask.size != expected.size:
                raise SystemExit(f"預期遮罩尺寸 {expected.size}，實際為 {mask.size}")
            pixels = mask.tobytes()
            if set(pixels) - {0, 255}:
                raise SystemExit("預期輸出為 0/255 二值遮罩")
        predicted = [pixel != 0 for pixel in pixels]
        reference = [pixel != 0 for pixel in expected.convert("L").tobytes()]
    intersection = sum(a and b for a, b in zip(predicted, reference))
    union = sum(a or b for a, b in zip(predicted, reference))
    miou = intersection / union if union else 0
    agreement = sum(a == b for a, b in zip(predicted, reference)) / len(reference)
    print(f"hmbb mIoU={miou:.9f} pixel_agreement={agreement:.9f}")
    if miou <= 0.9:
        raise SystemExit("hmbb mIoU 必須 > 0.9")


if __name__ == "__main__":
    action, assets, output = sys.argv[1:]
    {"prepare": prepare, "check": check}[action](Path(assets), Path(output))
