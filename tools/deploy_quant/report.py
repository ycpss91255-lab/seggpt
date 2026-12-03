"""把同一份量測紀錄轉為 Markdown 表格。"""
import json
import sys


def markdown(rows):
    fields = [("metric", "指標"), ("python", "Python")]
    if any("python_slim" in row for row in rows):
        fields[1] = ("python", "Python 上游 Conda")
        fields.append(("python_slim", "精簡 Python"))
    fields.extend([("rust", "Rust"), ("command", "指令"), ("artifact", "產物")])
    lines = [
        "| " + " | ".join(label for _, label in fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
    ]
    for row in rows:
        cells = [
            str(row.get(key, "—")).replace("|", r"\|").replace("\n", "<br>")
            for key, _ in fields
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(markdown(json.load(sys.stdin)), end="")
