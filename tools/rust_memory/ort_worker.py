"""以 Python CUDA EP 執行與部署量測相同的單案推論。"""

import argparse
import ctypes

import onnxruntime as ort

from common import OUTPUT, cases, inputs, load, postprocess
from ort_py import cuda_session


def checkpoint(event, expected):
    print(event, flush=True)
    if input() != expected:
        raise RuntimeError(f"預期收到 {expected}")


def main(case_id, malloc_trim=False):
    case = next(case for case in cases() if case["id"] == case_id)
    data = load(case)
    n = len(case["refs"])
    session = cuda_session(ort.InferenceSession, OUTPUT / "onnx" / f"seggpt_n{n}.onnx", n)
    session.disable_fallback()
    if malloc_trim:
        trim = ctypes.CDLL("libc.so.6").malloc_trim
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        trim(0)
    checkpoint("IDLE", "RUN")
    print("INFER", flush=True)
    pred, = session.run(None, inputs(*data))
    postprocess(pred, data[0].shape)
    checkpoint("DONE", "EXIT")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case_id")
    parser.add_argument("--malloc-trim", action="store_true")
    args = parser.parse_args()
    main(args.case_id, args.malloc_trim)
