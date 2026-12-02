"""量測單一 Linux 程序，工作程序以標記回報推論邊界。"""
import argparse
import json
import os
import selectors
import subprocess
import sys
import time
from pathlib import Path


def rss_bytes(pid):
    pages = Path(f"/proc/{pid}/statm").read_text().split()[1]
    return int(pages) * os.sysconf("SC_PAGE_SIZE")


def measure(command, timeout=900):
    start = time.monotonic()
    deadline = start + timeout
    peak = 0
    buffer = b""
    phase = "IDLE"
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            with selectors.DefaultSelector() as events:
                events.register(child.stdout, selectors.EVENT_READ)
                while phase != "EXIT":
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"等待 {phase} 逾時")
                    if phase == "DONE":
                        peak = max(peak, rss_bytes(child.pid))
                    if not events.select(min(0.01, remaining)):
                        continue
                    output = os.read(child.stdout.fileno(), 65536)
                    if not output:
                        raise RuntimeError(f"程序在 {phase} 前結束，狀態 {child.wait()}")
                    buffer += output
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        if line != phase.encode():
                            print(line.decode(errors="replace"), file=sys.stderr)
                            continue
                        now = time.monotonic()
                        if phase == "IDLE":
                            idle = rss_bytes(child.pid)
                            child.stdin.write(b"RUN\n")
                            child.stdin.flush()
                            phase = "INFER"
                        elif phase == "INFER":
                            infer_start = now
                            phase = "DONE"
                        else:
                            finished = now
                            peak = max(peak, rss_bytes(child.pid))
                            child.stdin.write(b"EXIT\n")
                            child.stdin.flush()
                            phase = "EXIT"
                            break
            status = child.wait(timeout=max(0, deadline - time.monotonic()))
            if status:
                raise subprocess.CalledProcessError(status, command)
        finally:
            if child.poll() is None:
                child.kill()
    return {
        "first_inference_seconds": finished - start,
        "inference_seconds": finished - infer_start,
        "process_seconds": time.monotonic() - start,
        "idle_rss_bytes": idle,
        "inference_peak_rss_bytes": peak,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    print(json.dumps(measure(command, args.timeout), indent=2))
