"""沿用 #35 的 benchmark，僅在模型 forward 啟用 CUDA autocast。"""
import argparse
from collections import Counter
from functools import wraps
from time import perf_counter

from common import OUTPUT, cases, load, postprocess, save_result, write_json
from torch_ref import backend, capture_reference, configure_reference_precision, torch


def trace_precision(ref, case):
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    counts = Counter()

    def dtypes(value):
        return ",".join(sorted({str(t.dtype).removeprefix("torch.") for t in tree_leaves(value)
                                if isinstance(t, torch.Tensor) and t.is_floating_point()}))

    class Trace(TorchDispatchMode):
        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            result = op(*args, **kwargs)
            inputs, outputs = dtypes((args, kwargs)), dtypes(result)
            if inputs or outputs:
                counts[str(op), inputs, outputs] += 1
            return result

    model = ref.service._predictor.model
    forward = model.forward

    @wraps(forward)
    def traced(*args, **kwargs):
        with Trace():
            return forward(*args, **kwargs)

    model.forward = traced
    try:
        ref.infer(*load(case), mode="instance")
    finally:
        model.forward = forward
    return [
        {"op": op, "inputs": inputs, "outputs": outputs, "calls": count}
        for (op, inputs, outputs), count in sorted(counts.items())
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    ref = backend()
    configure_reference_precision("fp32")
    if not str(ref.service._device).startswith("cuda"):
        raise RuntimeError("PyTorch autocast 量測需要 CUDA")
    model = ref.service._predictor.model
    forward = model.forward

    @wraps(forward)
    def mixed_forward(*args, **kwargs):
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            pred, aux = forward(*args, **kwargs)
        return pred.float(), aux

    model.forward = mixed_forward
    if args.trace:
        traces = {}
        for n in (1, 2):
            case = next(case for case in cases() if len(case["refs"]) == n)
            traces[case["id"]] = trace_precision(ref, case)
        write_json(OUTPUT / "fp16-mixed/autocast-ops.json", traces)
        return
    for case in cases():
        print(case["id"], flush=True)
        target, refs, masks = load(case)
        latency = {"end_to_end_ms": [], "prompt_ms": []}
        for iteration in range(13):
            start = perf_counter()
            result = ref.infer(target, refs, masks, mode="instance")
            elapsed = (perf_counter() - start) * 1000
            if iteration >= 3:
                latency["end_to_end_ms"].append(elapsed)
                latency["prompt_ms"].append(result["inference_latency_ms"])
        mask, pred = capture_reference(ref, target, refs, masks)
        if not (postprocess(pred, target.shape) == mask).all():
            raise ValueError(f"raw pred 重建的 mask 與 backend 不符：{case['id']}")
        save_result(OUTPUT / "fp16-mixed/torch-autocast", case, mask, pred, latency)


if __name__ == "__main__":
    main()
