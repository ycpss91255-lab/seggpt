"""量測工具的結構化輸出解析。"""
import json
from collections import Counter

LEVELS = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


def pip_count(raw):
    return len(json.loads(raw))


def crate_count(raw):
    return len(set(raw.splitlines()) - {""})


def advisories(records):
    groups = []
    for record in records:
        aliases = {record["id"], *(record.get("aliases") or [])}
        level = (record.get("severity") or "unknown").lower()
        level = level if level in LEVELS else "unknown"
        merged = []
        for names, existing in groups:
            if not names.isdisjoint(aliases):
                aliases.update(names)
                level = max((level, existing), key=lambda value: LEVELS.get(value, -1))
            else:
                merged.append((names, existing))
        groups = [*merged, (aliases, level)]
    return {
        "cves": sum(name.startswith("CVE-") for names, _ in groups for name in names),
        "advisories": len(groups),
        "severity": dict(Counter(level for _, level in groups)),
    }


def geiger_counts(raw):
    counts = Counter()
    for package in raw["packages"]:
        for kind, tally in package["unsafety"]["used"].items():
            counts[kind] += tally["unsafe_"]
    return dict(counts)


def normalize_cargo_tree(raw):
    import re

    return re.sub(r" \(/ws/[^\n()]*\)(?=\s*(?:$|\(\*\)))", "", raw, flags=re.MULTILINE)


if __name__ == "__main__":
    import sys

    sys.stdout.write(normalize_cargo_tree(sys.stdin.read()))
