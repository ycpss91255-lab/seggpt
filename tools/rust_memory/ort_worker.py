"""以 Python CUDA EP 執行與部署量測相同的單案推論。"""

import sys

import onnxruntime as ort

from common import OUTPUT, cases, inputs, load, postprocess
from ort_py import cuda_session


def checkpoint(event, expected):
    print(event, flush=True)
    if input() != expected:
        raise RuntimeError(f"預期收到 {expected}")


def main(case_id):
    case = next(case for case in cases() if case["id"] == case_id)
    data = load(case)
    n = len(case["refs"])
    session = cuda_session(ort.InferenceSession, OUTPUT / "onnx" / f"seggpt_n{n}.onnx", n)
    session.disable_fallback()
    checkpoint("IDLE", "RUN")
    print("INFER", flush=True)
    pred, = session.run(None, inputs(*data))
    postprocess(pred, data[0].shape)
    checkpoint("DONE", "EXIT")


if __name__ == "__main__":
    main(sys.argv[1])
