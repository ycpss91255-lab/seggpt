#!/usr/bin/env bash
set -euo pipefail
workspace=$(bash tools/deploy_quant/workspace.sh)
checkout="/ws/$(realpath --relative-to="$workspace" .)"
out="$workspace/output/i54/official-runtime"
mkdir -p "$out"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools/rust_memory:tools/deploy_quant \
    python3 -c 'from baseline import check_gpu; print(check_gpu())' > "$out/check-preflight.txt"
python3 - "$workspace" <<'PY'
import json
from pathlib import Path
import subprocess
import sys

workspace = Path(sys.argv[1])
out = workspace / "output/i54/official-runtime"
root = "/ws/data/testset"
cases = json.loads((workspace / "data/testset/cases.json").read_text())
for mode, image, flags in (
    ("cuda", "seggpt-i54-runtime:local", ["/ws/output/i39/models"]),
    ("tensorrt", "seggpt-i54-runtime-prebuilt:local",
     ["--tensorrt-context", "/ws/.cache/i54/runtime-context"]),
):
    masks = out / mode
    masks.mkdir(exist_ok=True)
    for case in cases:
        case_id = case["id"]
        refs = [f"{root}/{ref[key]}" for ref in case["refs"] for key in ("image", "mask")]
        mask = masks / f"{case_id}.png"
        with (masks / f"{case_id}.log").open("w") as log:
            subprocess.run([
                "docker", "run", "--rm", "--network", "none", "--device", "/dev/dxg",
                "-v", "/usr/lib/wsl:/usr/lib/wsl:ro", "-v", f"{workspace}:/ws",
                "-e", "NVIDIA_TF32_OVERRIDE=0", image, *flags, f"{root}/{case['target']}",
                f"/ws/{mask.relative_to(workspace)}", *refs,
            ], check=True, stdout=log, stderr=subprocess.STDOUT)
PY
docker run --rm -i --network none -v "$workspace:/ws" -e PYTHONDONTWRITEBYTECODE=1 \
    seggpt-i54-toolchain:local python - "$checkout/test/assets" <<'PY'
import json
from pathlib import Path
import sys

from PIL import Image

out = Path("/ws/output/i54/official-runtime")
reference = Path("/ws/output/torch-fp32")
cases = json.loads(Path("/ws/data/testset/cases.json").read_text())
report = {}
for mode in ("cuda", "tensorrt"):
    rows = {}
    for case in cases:
        case_id = case["id"]
        with Image.open(out / mode / f"{case_id}.png") as actual:
            with Image.open(reference / case_id / "mask.png") as expected:
                if actual.size != expected.size:
                    raise ValueError(f"{mode} {case_id} 遮罩尺寸不同")
                pixels = actual.convert("L").tobytes()
                golden = expected.convert("L").tobytes()
                rows[case_id] = sum(a == b for a, b in zip(pixels, golden)) / len(golden)
    report[mode] = {"passed": sum(value >= .999 for value in rows.values()),
                    "total": len(rows), "minimum": min(rows.values()), "cases": rows}
    with Image.open(out / mode / "hmbb.png") as mask:
        with Image.open(Path(sys.argv[1]) / "expected/output_hmbb_3.png") as expected:
            if mask.mode != "L" or mask.size != expected.size:
                raise ValueError(f"{mode} hmbb 遮罩格式或尺寸不符")
            pixels = list(zip(mask.tobytes(), expected.convert("L").tobytes()))
            if any(a not in (0, 255) for a, _ in pixels):
                raise ValueError(f"{mode} hmbb 遮罩有非二值像素")
    report[mode]["hmbb_miou"] = sum(bool(a and b) for a, b in pixels) / sum(
        bool(a or b) for a, b in pixels
    )
(out / "agreement.json").write_text(json.dumps(report, indent=2) + "\n")
print({mode: {key: value for key, value in result.items() if key != "cases"}
       for mode, result in report.items()})
if not all(result["passed"] == result["total"] == 36 and result["hmbb_miou"] > .9
           for result in report.values()):
    raise SystemExit("有案例未通過 0.999 一致率或 hmbb mIoU > 0.9 門檻")
PY
