"""只解壓並轉換測試用的 DAVIS 幀。"""
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

def write_png(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if image is None or not cv2.imwrite(str(path), image):
        raise OSError(f"無法寫入 {path}")


def read_image(path, mode):
    image = cv2.imread(str(path), mode)
    if image is None:
        raise ValueError(f"無法解碼 {path}")
    return image


def build_testset(archive, assets, output):
    entries = []
    with ZipFile(archive) as source:
        names = sorted(source.namelist())
        split = next(name for name in names if name.endswith("ImageSets/2017/val.txt"))
        prefix = split.removesuffix("ImageSets/2017/val.txt")
        sequences = source.read(split).decode().split()
        for index, seq in enumerate(sequences):
            folder = f"{prefix}JPEGImages/480p/{seq}/"
            frames = [name for name in names if name.startswith(folder) and name.endswith(".jpg")]
            if not frames or (index < 5 and len(frames) < 6):
                raise ValueError(f"DAVIS 序列幀數不足：{seq}")

            def frame(number):
                name = frames[number]
                stem = name.removeprefix(folder).removesuffix(".jpg")
                image_path = f"davis/{seq}/{stem}.png"
                mask_path = f"davis/{seq}/{stem}_mask.png"
                image = cv2.imdecode(np.frombuffer(source.read(name), np.uint8), cv2.IMREAD_COLOR)
                annotation = f"{prefix}Annotations/480p/{seq}/{stem}.png"
                # DAVIS 標籤是 PNG 的調色盤索引，須保留 object id。
                with source.open(annotation) as stream, Image.open(stream) as labels:
                    mask = (np.asarray(labels) == 1).astype(np.uint8) * 255
                write_png(output / image_path, image)
                write_png(output / mask_path, mask)
                return {"image": image_path, "mask": mask_path}

            ref, target = frame(0), frame(len(frames) // 2)
            case = {"id": f"{seq}-n1", "target": target["image"], "gt": target["mask"], "refs": [ref]}
            entries.append(case)
            if index < 5:
                entries.append({**case, "id": f"{seq}-n2", "refs": [ref, frame(5)]})

    for number in (1, 2, 3):
        name = f"hmbb_{number}"
        image = read_image(assets / "hmbb" / f"{name}.jpg", cv2.IMREAD_COLOR)
        write_png(output / f"{name}.png", image)
        if number < 3:
            mask = read_image(assets / "hmbb" / f"{name}_target.png", cv2.IMREAD_GRAYSCALE)
            write_png(output / f"{name}_mask.png", (mask > 0).astype(np.uint8) * 255)
    expected = read_image(assets / "expected/output_hmbb_3.png", cv2.IMREAD_GRAYSCALE)
    write_png(output / "hmbb_gt.png", (expected > 0).astype(np.uint8) * 255)
    entries.append({"id": "hmbb", "target": "hmbb_3.png", "gt": "hmbb_gt.png",
                    "refs": [{"image": f"hmbb_{i}.png", "mask": f"hmbb_{i}_mask.png"}
                             for i in (1, 2)]})
    (output / "cases.json").write_text(json.dumps(entries, indent=2) + "\n")
    return entries


def main():
    checkout = Path(__file__).resolve().parents[2]
    workspace = checkout.parents[1]
    entries = build_testset(workspace / "data/davis/DAVIS-2017-trainval-480p.zip",
                            checkout / "test/assets", workspace / "data/testset")
    print(f"已產生 {len(entries)} 個案例")


if __name__ == "__main__":
    main()
