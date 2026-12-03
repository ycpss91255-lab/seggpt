"""在同一路徑基準上核對案例退化，並量化預測值相對偏移。"""
import argparse
import json
from pathlib import Path


def compare_rows(control, candidate):
    if not control or control.keys() != candidate.keys():
        raise ValueError("兩組結果必須包含相同案例")
    return {
        "control_failures": sorted(case for case, rate in control.items() if rate < .999),
        "new_failures": sorted(case for case, rate in candidate.items()
                               if rate < .999 <= control[case]),
        "worst_case": min(candidate, key=candidate.get),
        "cases": {case: {"control": control[case], "candidate": rate}
                  for case, rate in candidate.items()},
    }


def main():
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()

    def agreements(path):
        rows = json.loads((path / "cases-summary.json").read_text())
        return {row["id"]: row["agreement"] for row in rows}

    result = compare_rows(agreements(args.control), agreements(args.candidate))
    for case, row in result["cases"].items():
        first = np.fromfile(args.control / case / "pred.f32", dtype="<f4")
        second = np.fromfile(args.candidate / case / "pred.f32", dtype="<f4")
        shift = np.abs(first - second)
        row["nonfinite_predictions"] = int((~np.isfinite(second)).sum())
        finite = shift[np.isfinite(shift)]
        row["mean_abs_raw_shift"] = float(finite.mean()) if finite.size else None
        row["max_abs_raw_shift"] = float(finite.max()) if finite.size else None
    path = args.candidate / "vs-strong-fp32.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(result["worst_case"], result["control_failures"], result["new_failures"])


if __name__ == "__main__":
    main()
