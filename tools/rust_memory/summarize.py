"""彙整 #54 的量測中位數與失敗樣本。"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


METRICS = (
    "idle_rss_bytes", "inference_peak_rss_bytes", "first_inference_seconds", "inference_seconds",
)
SMAPS = ("idle_smaps", "inference_peak_smaps")


def median_snapshot(snapshots):
    fields = snapshots[0].keys() - {"libraries"}
    paths = set().union(*(snapshot["libraries"] for snapshot in snapshots))
    return {
        **{key: median(snapshot[key] for snapshot in snapshots) for key in sorted(fields)},
        "libraries": {
            path: median(snapshot["libraries"].get(path, 0) for snapshot in snapshots)
            for path in sorted(paths)
        },
    }


def summarize(samples):
    modes = defaultdict(list)
    for sample in samples:
        modes[sample["mode"]].append(sample)

    result = {}
    for mode, entries in modes.items():
        valid = [entry for entry in entries if "error" not in entry]
        row = {
            "samples": len(valid),
            "errors": [
                {"sample": entry["sample"], "error": entry["error"]}
                for entry in entries if "error" in entry
            ],
        }
        if valid:
            row.update({key: median(entry[key] for entry in valid) for key in METRICS})
            row.update({key: median_snapshot([entry[key] for entry in valid]) for key in SMAPS})
        result[mode] = row
    return result


def table(modes):
    header = "| 模式 | 取樣點 | 成功輪數 | RSS | 匿名頁 | 函式庫 | 模型映射 | 其他 | rollup RSS |"
    lines = [header, "|" + "---|" * 9]
    for mode, row in modes.items():
        for key, label, metric in zip(SMAPS, ("閒置", "推論峰值"), METRICS[:2]):
            if key not in row:
                continue
            snap = row[key]
            values = [row[metric], *(snap[k] for k in (
                "anonymous_bytes", "library_bytes", "model_bytes", "other_bytes", "rollup_rss_bytes",
            ))]
            cells = [mode, label, str(row["samples"]), *(f"{v / 2**20:.1f}" for v in values)]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def experiment_row(rss, acceptance):
    cases = acceptance.get("cases", {})
    latency = defaultdict(list)
    for case in cases.values():
        if "median_ms" in case:
            latency[case["n"]].append(case["median_ms"])
    return {
        "idle_mib": rss["idle_rss_bytes"] / 2**20 if "idle_rss_bytes" in rss else None,
        "peak_mib": rss["inference_peak_rss_bytes"] / 2**20 if "inference_peak_rss_bytes" in rss else None,
        "first_inference_seconds": rss.get("first_inference_seconds"),
        "errors": rss["errors"],
        "passed": acceptance.get("passed"),
        "total": acceptance.get("total"),
        "minimum_agreement": min((case["agreement"] for case in cases.values() if "agreement" in case), default=None),
        "missing_cases": [name for name, case in cases.items() if "error" in case],
        "latency_ms": {
            n: {key: median(v[key] for v in rows) for key in rows[0]}
            for n, rows in sorted(latency.items())
        },
    }


def experiments(folder):
    rows = {}
    for rss_path in sorted(folder.glob("*/rss.json")):
        name = rss_path.parent.name
        parity = rss_path.with_name("agreement.json")
        acceptance = json.loads(parity.read_text()) if parity.is_file() else {}
        stats = summarize(json.loads(rss_path.read_text()))
        rows[name] = experiment_row(stats[name], acceptance)
    return rows


def experiment_table(rows):
    header = "| 設定 | 閒置 MiB | 峰值 MiB | 冷啟動 s | 一致率達標 | 最差一致率 | N=1 純推論／端到端 ms | N=2 純推論／端到端 ms |"
    lines = [header, "|" + "---|" * 8]

    def fmt(value, digits):
        return "—" if value is None else f"{value:.{digits}f}"

    for name, row in rows.items():
        parity = "—" if row["total"] is None else f'{row["passed"]}/{row["total"]}'
        cells = [
            name, fmt(row["idle_mib"], 1), fmt(row["peak_mib"], 1),
            fmt(row["first_inference_seconds"], 2), parity, fmt(row["minimum_agreement"], 8),
        ]
        for n in (1, 2):
            values = row["latency_ms"].get(n)
            cells.append("—" if values is None else f'{values["session_ms"]:.2f}／{values["end_to_end_ms"]:.2f}')
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--experiments", action="store_true")
    args = parser.parse_args()
    if args.experiments:
        modes = experiments(args.input)
        stem = args.input / "experiment-summary"
        markdown = experiment_table(modes)
    else:
        modes = summarize(json.loads(args.input.read_text()))
        stem = args.input.with_name("baseline-summary")
        markdown = table(modes)
    stem.with_suffix(".json").write_text(json.dumps(modes, indent=2) + "\n")
    stem.with_suffix(".md").write_text(markdown)
