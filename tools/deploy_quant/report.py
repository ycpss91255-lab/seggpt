"""把同一份量測紀錄轉為 Markdown 表格。"""
import json
import sys


def markdown(rows):
    lines = ["| 指標 | Python | Rust | 指令 | 產物 |", "| --- | --- | --- | --- | --- |"]
    for row in rows:
        cells = [
            str(row[key]).replace("|", r"\|").replace("\n", "<br>")
            for key in ("metric", "python", "rust", "command", "artifact")
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(markdown(json.load(sys.stdin)), end="")
