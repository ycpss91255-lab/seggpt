"""逐案比對 PyTorch FP32，保留門檻與端到端／純推論延遲。"""

import argparse
from pathlib import Path
from statistics import median

from common import OUTPUT, cases, write_json
from compare import agreement, read_result


def verify(folder):
    records = {}
    for case in cases():
        case_id = case["id"]
        expected = read_result(OUTPUT / "torch-fp32" / case_id)
        observed = read_result(folder / "cases" / case_id)
        if expected is None or observed is None:
            records[case_id] = {"error": "缺少 PyTorch FP32 或實驗結果"}
            continue
        records[case_id] = {
            "agreement": agreement(expected[0], observed[0]),
            "n": len(case["refs"]),
            "median_ms": {key: median(values) for key, values in observed[2].items()},
        }
    passed = sum(row.get("agreement", 0) >= 0.999 for row in records.values())
    return {"passed": passed, "total": len(records), "cases": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    report = verify(folder)
    write_json(folder / "agreement.json", report)
    if report["passed"] != 36 or report["total"] != 36:
        raise SystemExit(f"一致率達標 {report['passed']}/{report['total']}")
