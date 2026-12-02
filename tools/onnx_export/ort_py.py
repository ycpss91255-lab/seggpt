"""在獨立的 ORT process 驗證 ONNX 匯出。"""
import argparse
from time import perf_counter

from common import OUTPUT, cases, inputs, load, postprocess, save_result


def cuda_session(factory, path):
    session = factory(str(path), providers=[
        ("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider",
    ])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"CUDA EP 初始化失敗：{session.get_providers()}")
    return session


def main():
    import onnxruntime as ort

    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    entries = cases(args.sweep)
    for n in sorted({len(case["refs"]) for case in entries}):
        session = cuda_session(ort.InferenceSession, OUTPUT / "onnx" / f"seggpt_n{n}.onnx")
        session.disable_fallback()
        for case in entries:
            if len(case["refs"]) != n:
                continue
            print(case["id"], flush=True)
            data = load(case)
            latency = {"session_ms": [], "end_to_end_ms": []}
            for iteration in range(13):
                start = perf_counter()
                prepared = inputs(*data)
                inference = perf_counter()
                pred, = session.run(None, prepared)
                inferred = perf_counter()
                mask = postprocess(pred, data[0].shape)
                if iteration >= 3:
                    latency["session_ms"].append((inferred - inference) * 1000)
                    latency["end_to_end_ms"].append((perf_counter() - start) * 1000)
            save_result(OUTPUT / "ort-py", case, mask, pred, latency)
        del session


if __name__ == "__main__":
    main()
