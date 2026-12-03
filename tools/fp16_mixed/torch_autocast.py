"""沿用 #35 的 benchmark，僅在模型 forward 啟用 CUDA autocast。"""
from functools import wraps
from time import perf_counter

from common import OUTPUT, cases, load, save_result
from torch_ref import backend, capture_reference, configure_reference_precision, torch


def main():
    ref = backend()
    configure_reference_precision("fp32")
    model = ref.service._predictor.model
    forward = model.forward

    @wraps(forward)
    def mixed_forward(*args, **kwargs):
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            pred, aux = forward(*args, **kwargs)
        return pred.float(), aux

    model.forward = mixed_forward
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
        save_result(OUTPUT / "fp16-mixed/torch-autocast", case, mask, pred, latency)


if __name__ == "__main__":
    main()
