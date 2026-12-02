"""在獨立的 ORT process 驗證 ONNX 匯出。"""
import argparse
from time import perf_counter

from common import OUTPUT, cases, inputs, load, postprocess, save_result


def cuda_session(factory, path, n=1):
    options = {"use_tf32": "0"}
    if n >= 4:
        # 大型 sweep 避免 arena 以二次方倍增，以及 cuDNN exhaustive 搜尋的暫存。
        options.update(arena_extend_strategy="kSameAsRequested",
                       cudnn_conv_algo_search="HEURISTIC")
    if n == 8:
        # 在 16 GiB 驗證 GPU 預留空間給 CUDA context 與 cuDNN。
        options.update(cudnn_conv_use_max_workspace="0", gpu_mem_limit=str(15 * 1024**3))
    session = factory(str(path), providers=[
        ("CUDAExecutionProvider", options), "CPUExecutionProvider",
    ])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"CUDA EP 初始化失敗：{session.get_providers()}")
    return session


def ort_cases(sweep, n):
    selected = cases(sweep)
    return selected if n is None else [case for case in selected if len(case["refs"]) == n]


def main():
    import onnxruntime as ort

    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--n", type=int, choices=(1, 2, 4, 8))
    args = parser.parse_args()
    entries = ort_cases(args.sweep, args.n)
    for n in sorted({len(case["refs"]) for case in entries}):
        session = cuda_session(ort.InferenceSession, OUTPUT / "onnx" / f"seggpt_n{n}.onnx", n=n)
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
