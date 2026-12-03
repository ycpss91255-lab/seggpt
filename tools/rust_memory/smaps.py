"""從 Linux smaps 統計常駐頁面，並保留未歸類的映射。"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re


HEADER = re.compile(
    r"^[\da-f]+-[\da-f]+\s+[r-][w-][x-][ps]\s+[\da-f]+"
    r"\s+[\da-f]+:[\da-f]+\s+\d+\s*(.*)$"
)
FIELD = re.compile(r"^(Rss|Anonymous):\s+(\d+)\s+kB$")
LIBRARY = re.compile(r"\.so(?:\.[^/]+)?$")
MODEL = re.compile(r"\.(?:onnx(?:[._]data)?|pth|pt|safetensors|engine|plan)$")


def rollup_rss(snapshot):
    for line in snapshot.splitlines():
        field = FIELD.fullmatch(line)
        if field and field[1] == "Rss":
            return int(field[2]) * 1024
    raise ValueError("smaps_rollup 缺少 Rss 欄位")


def mappings(snapshot):
    path = None
    fields = {}
    for line in snapshot.splitlines():
        header = HEADER.fullmatch(line)
        if header:
            if path is not None:
                yield path, fields
            path = header[1].removesuffix(" (deleted)")
            fields = {}
        elif (field := FIELD.fullmatch(line)) and path is not None:
            fields[field[1]] = int(field[2]) * 1024
    if path is not None:
        yield path, fields


def classify(snapshot, model_paths=()):
    result = dict.fromkeys(
        ("rss_bytes", "anonymous_bytes", "library_bytes", "model_bytes", "other_bytes"), 0
    )
    libraries = Counter()
    model_paths = set(model_paths)
    for path, fields in mappings(snapshot):
        rss = fields["Rss"]
        anonymous = fields["Anonymous"]
        file_rss = rss - anonymous
        result["rss_bytes"] += rss
        result["anonymous_bytes"] += anonymous
        if path in model_paths or (path.startswith("/") and MODEL.search(path)):
            result["model_bytes"] += file_rss
        elif path.startswith("/") and LIBRARY.search(Path(path).name):
            result["library_bytes"] += file_rss
            libraries[path] += file_rss
        else:
            result["other_bytes"] += file_rss
    result["libraries"] = dict(sorted(libraries.items()))
    return result


def read_snapshot(pid, model_paths=()):
    proc = Path("/proc") / str(pid)
    # 兩份檔案各自取樣，程序執行中兩次讀值可能不同。
    result = classify((proc / "smaps").read_text(errors="surrogateescape"), model_paths)
    result["rollup_rss_bytes"] = rollup_rss((proc / "smaps_rollup").read_text())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("--model-path", action="append", default=[])
    args = parser.parse_args()
    print(json.dumps(read_snapshot(args.pid, args.model_path), indent=2))
