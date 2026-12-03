"""量測一組 Rust 設定，保留逐輪 RSS 與 36 案例的原始結果。"""

import argparse
import json
from pathlib import Path
import re
import subprocess

from baseline import CHECKOUT, check_gpu
from runtime import output, run
from smaps import read_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--memory", default="baseline", choices=(
        "baseline", "trim", "no-cpu-arena", "no-memory-pattern",
        "device-initializers", "no-prepacking", "external-direct",
    ))
    parser.add_argument("--ep", default="cuda", choices=("cuda", "tensorrt", "tensorrt-only"))
    parser.add_argument("--model-dir", default="/ws/output/onnx")
    parser.add_argument("--engine-cache")
    parser.add_argument("--image", default="seggpt-i44-rust:local")
    parser.add_argument("--ld-preload")
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name) or args.samples < 1:
        parser.error("請使用有效的實驗名稱與取樣輪數")

    workspace = Path(output(["bash", str(CHECKOUT / "tools/deploy_quant/workspace.sh")]))
    out = workspace / "output/i54" / args.name
    out.mkdir(parents=True)
    cache = args.engine_cache or f"/ws/.cache/i54/{args.name}"
    env = ["-e", f"SEGGPT_MEMORY_EXPERIMENT={args.memory}", "-e", "NVIDIA_TF32_OVERRIDE=0"]
    if args.ld_preload:
        env += ["-e", f"LD_PRELOAD={args.ld_preload}"]
    results = []
    for sample in range(args.samples):
        (out / f"preflight-{sample}.txt").write_text(check_gpu() + "\n")
        result = run(out, workspace, args.name, sample, (
            *env, "--entrypoint", "/ws/output/i54/bin/rust_memory", args.image,
            args.ep, "bike-packing-n1", args.model_dir, cache,
        ), snapshot_rss=read_snapshot)
        results.append({"mode": args.name, "sample": sample, **result})
        (out / "rss.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / "preflight-cases.txt").write_text(check_gpu() + "\n")
    command = [
        "docker", "run", "--rm", "--network", "none", "--device", "/dev/dxg",
        "-v", "/usr/lib/wsl:/usr/lib/wsl:ro", "-v", f"{workspace}:/ws",
        *env, "--entrypoint", "/ws/output/i54/bin/seggpt_rs", args.image,
        "--ep", args.ep, "--model-dir", args.model_dir, "--engine-cache", cache,
        "--output", f"/ws/output/i54/{args.name}/cases",
    ]
    with (out / "cases.log").open("w") as log:
        log.write(json.dumps(command) + "\n")
        log.flush()
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    if any("error" in result for result in results):
        raise SystemExit(f"部分 RSS 取樣失敗，請讀 {out / 'rss.json'}")


if __name__ == "__main__":
    main()
