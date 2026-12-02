import io
import json
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from make_testset import build_testset


def test_build_testset(tmp_path):
    sequences = [f"seq{i}" for i in range(6)]
    archive = tmp_path / "davis.zip"
    with ZipFile(archive, "w") as source:
        source.writestr("DAVIS/ImageSets/2017/val.txt", "\n".join(sequences))
        for seq in sequences:
            for frame in reversed(range(8)):
                image = np.full((2, 3, 3), frame * 20, dtype=np.uint8)
                source.writestr(f"DAVIS/JPEGImages/480p/{seq}/{frame:05}.jpg",
                                cv2.imencode(".jpg", image)[1].tobytes())
                label = Image.fromarray(np.array([[0, 1, 2], [2, 1, 0]], dtype=np.uint8))
                label.putpalette([0, 0, 0, 250, 10, 30, 10, 250, 30] + [0] * 759)
                encoded = io.BytesIO()
                label.save(encoded, format="PNG")
                source.writestr(f"DAVIS/Annotations/480p/{seq}/{frame:05}.png",
                                encoded.getvalue())

    assets = tmp_path / "assets"
    (assets / "hmbb").mkdir(parents=True)
    (assets / "expected").mkdir()
    for number in (1, 2, 3):
        cv2.imwrite(str(assets / f"hmbb/hmbb_{number}.jpg"),
                    np.full((2, 3, 3), number * 20, dtype=np.uint8))
    mask = np.array([[0, 255, 0], [0, 255, 0]], dtype=np.uint8)
    for path in ("hmbb/hmbb_1_target.png", "hmbb/hmbb_2_target.png",
                 "expected/output_hmbb_3.png"):
        cv2.imwrite(str(assets / path), mask)

    output = tmp_path / "output"
    build_testset(archive, assets, output)
    cases = {case["id"]: case for case in json.loads((output / "cases.json").read_text())}
    assert set(cases) == ({f"{seq}-n1" for seq in sequences}
                          | {f"{seq}-n2" for seq in sequences[:5]} | {"hmbb"})

    for name, case in cases.items():
        hmbb = name == "hmbb"
        target = cv2.imread(str(output / case["target"]), cv2.IMREAD_COLOR)
        assert case["target"].endswith(".png")
        np.testing.assert_array_equal(target, 60 if hmbb else 80)
        np.testing.assert_array_equal(cv2.imread(str(output / case["gt"]), -1), mask)
        expected_refs = [20, 40] if hmbb else ([0, 100] if name.endswith("-n2") else [0])
        assert len(case["refs"]) == len(expected_refs)
        for ref, expected in zip(case["refs"], expected_refs):
            assert ref["image"].endswith(".png")
            np.testing.assert_array_equal(cv2.imread(str(output / ref["image"])), expected)
            np.testing.assert_array_equal(cv2.imread(str(output / ref["mask"]), -1), mask)
