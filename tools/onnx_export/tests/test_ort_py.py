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


def test_large_ort_sweep_uses_bounded_cuda_allocation(monkeypatch):
    import ort_py

    selected = {"id": "sweep-n4", "refs": [{}] * 4}
    monkeypatch.setattr(ort_py, "cases", lambda sweep: [
        {"id": "sweep-n2", "refs": [{}, {}]}, selected,
    ])
    assert ort_py.ort_cases(sweep=True, n=4) == [selected]

    def factory(path, providers):
        assert providers[0][1] == {
            "use_tf32": "0",
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
        }

        class Session:
            def get_providers(self):
                return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        return Session()

    ort_py.cuda_session(factory, "seggpt_n4.onnx", n=4)
