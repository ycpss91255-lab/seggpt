"""把每個案例的遮罩一致率、原始延遲及建置紀錄彙整成表格。"""
import argparse
import json
from pathlib import Path
import re


def percentiles(samples):
    samples = sorted(samples)

    def interpolate(fraction):
        index = (len(samples) - 1) * fraction
        lower = int(index)
        upper = min(lower + 1, len(samples) - 1)
        return samples[lower] + (index - lower) * (samples[upper] - samples[lower])

    return tuple(interpolate(q) for q in (0.5, 0.1, 0.9))


def summarize(rows, build_seconds):
    groups = {}
    for n in sorted({row["n"] for row in rows}):
        members = [row for row in rows if row["n"] == n]
        groups[n] = {
            key: percentiles([sample for row in members for sample in row[key]])
            for key in ("end_to_end_ms", "session_ms")
        }
        groups[n]["build_s"] = build_seconds.get(n)
    return {
        "minimum": min(row["agreement"] for row in rows),
        "passed": sum(row["agreement"] >= 0.999 for row in rows),
        "total": len(rows),
        "groups": groups,
    }


def markdown(configs):
    lines = [
        "| 配置 | N | 最低一致率（全測試集） | 達標（全測試集） | 端到端 ms（p10 / p90） | Session ms（p10 / p90） | Engine 建置 s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in configs.items():
        for n, group in result["groups"].items():
            e2e, session = (
                "{:.2f} ({:.2f} / {:.2f})".format(*group[key])
                for key in ("end_to_end_ms", "session_ms")
            )
            build = "—" if group["build_s"] is None else f'{group["build_s"]:.2f}'
            lines.append(
                f'| {name} | {n} | {result["minimum"]:.6f} | {result["passed"]}/{result["total"]} '
                f'| {e2e} | {session} | {build} |'
            )
    return "\n".join(lines) + "\n"


def cold_build(directory, n):
    direct = directory / f"build-n{n}.json"
    if direct.exists():
        return json.loads(direct.read_text())["build_s"]
    log = directory / f"cold-n{n}.log"
    matches = re.findall(r"TensorRT engine build for .* took: (\d+)ms", log.read_text())
    if not matches:
        raise ValueError(f"{log} 中沒有 engine 建置時間")
    return sum(map(int, matches)) / 1000


def main():
    from common import OUTPUT, cases, read_image, write_json

    parser = argparse.ArgumentParser()
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    results = {}
    for directory in args.directories:
        rows = []
        torch = directory.name == "torch-autocast"
        for case in cases():
            case_id = case["id"]
            reference = read_image(OUTPUT / "torch-fp32" / case_id / "mask.png", False)
            mask = read_image(directory / case_id / "mask.png", False)
            if mask.shape != reference.shape:
                raise ValueError(f"{directory.name}/{case_id} 的遮罩大小與基準不符")
            latency = json.loads((directory / case_id / "latency.json").read_text())
            rows.append({
                "id": case_id,
                "n": len(case["refs"]),
                "agreement": float(((mask > 0) == (reference > 0)).mean()),
                "end_to_end_ms": latency["end_to_end_ms"],
                "session_ms": latency["prompt_ms" if torch else "session_ms"],
            })
        builds = {} if torch else {n: cold_build(directory, n) for n in {row["n"] for row in rows}}
        results[directory.name] = summarize(rows, builds)
        write_json(directory / "cases-summary.json", rows)
    output = OUTPUT / "fp16-mixed"
    write_json(output / "summary.json", results)
    (output / "summary.md").write_text(markdown(results))
    print(markdown(results), end="")


if __name__ == "__main__":
    main()
