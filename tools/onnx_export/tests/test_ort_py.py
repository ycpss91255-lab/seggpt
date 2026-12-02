import pytest


def test_ort_session_requires_cuda_with_tf32_disabled():
    from ort_py import cuda_session

    calls = []

    class Session:
        def __init__(self, path, providers):
            calls.append((path, providers))

        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    cuda_session(Session, "seggpt.onnx")
    assert calls == [("seggpt.onnx", [
        ("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider",
    ])]

    class CpuSession(Session):
        def get_providers(self):
            return ["CPUExecutionProvider"]

    with pytest.raises(RuntimeError, match="CUDA EP"):
        cuda_session(CpuSession, "seggpt.onnx")
