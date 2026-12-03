"""以 #44 的原始 statm 取樣重測 Python 與選定的 Rust 設定。"""

import argparse
import json
from pathlib import Path

from baseline import CHECKOUT, check_gpu
from runtime import output, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--cuda-image", default="seggpt-i44-rust:local")
    parser.add_argument("--trt-image", default="seggpt-i44-rust:local")
    parser.add_argument("--trt-mode", choices=("tensorrt", "tensorrt-only"), default="tensorrt")
    parser.add_argument("--trt-model-dir", default="/ws/.cache/i54/epcontext")
    parser.add_argument("--trt-cache", default="/ws/.cache/i54/epcontext/engines")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples 必須大於零")

    workspace = Path(output(["bash", str(CHECKOUT / "tools/deploy_quant/workspace.sh")]))
    out = workspace / "output/i54/deployment"
    out.mkdir(parents=True, exist_ok=True)
    case = "bike-packing-n1"
    worker = ("--entrypoint", "/ws/output/i54/bin/rust_memory")
    plans = {
        "python": ("seggpt-i44-python-slim:local", case),
        "rust-cuda": (
            *worker, args.cuda_image, "cuda", case, "/ws/output/onnx", "/ws/.cache/i54/deployment",
        ),
        "rust-tensorrt-prebuilt": (
            "-e", "NVIDIA_TF32_OVERRIDE=0", *worker,
            args.trt_image, args.trt_mode, case, args.trt_model_dir, args.trt_cache,
        ),
    }
    results = []
    for sample in range(args.samples):
        for mode, command in plans.items():
            (out / f"{mode}-{sample}-preflight.txt").write_text(check_gpu() + "\n")
            print(f"{mode} {sample + 1}/{args.samples}", flush=True)
            result = run(out, workspace, mode, sample, command)
            results.append({"mode": mode, "sample": sample, **result})
            (out / "runtime.json").write_text(json.dumps(results, indent=2) + "\n")
    if any("error" in result for result in results):
        raise SystemExit("部分部署重量失敗，請讀 deployment/runtime.json")


if __name__ == "__main__":
    main()
