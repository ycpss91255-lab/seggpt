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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    modes = summarize(json.loads(args.input.read_text()))
    args.input.with_name("baseline-summary.json").write_text(json.dumps(modes, indent=2) + "\n")
    args.input.with_name("baseline-summary.md").write_text(table(modes))
