"""以既有 SegGPTBackend 產生 PyTorch 參考資料。"""
import argparse
import os
from time import perf_counter

from common import OUTPUT, cases, load, postprocess, save_result
from torch_model import backend, torch


def capture_reference(ref, target, refs, masks):
    model = ref.service._predictor.model
    captured = None

    def capture(_module, _args, output):
        nonlocal captured
        captured = output[0]

    with model.register_forward_hook(capture):
        result = ref.infer(target, refs, masks, mode="instance")
    pred = model.unpatchify(captured)
    return result["mask"][0], pred[:1, :, pred.shape[2] // 2:, :].cpu().numpy()


def configure_reference_precision(precision):
    # backend 的 fp32 模式保留 cuDNN 預設的 TF32；驗證參考值需使用純 FP32。
    torch.backends.cudnn.allow_tf32 = precision == "tf32"


def reference_cases(sweep, n):
    selected = cases(sweep)
    return selected if n is None else [case for case in selected if len(case["refs"]) == n]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--n", type=int, choices=(1, 2, 4, 8))
    args = parser.parse_args()
    precision = os.environ.get("SEGGPT_PRECISION", "fp32")
    ref = backend()
    configure_reference_precision(precision)
    if not str(ref.service._device).startswith("cuda"):
        raise RuntimeError("PyTorch 參考推論需要 CUDA")
    print(torch.cuda.get_device_name(), precision, flush=True)
    for case in reference_cases(args.sweep, args.n):
        print(case["id"], flush=True)
        target, refs, masks = load(case)
        latency = {"end_to_end_ms": [], "prompt_ms": []}
        for iteration in range(13):
            start = perf_counter()
            result = ref.infer(target, refs, masks)
            elapsed = (perf_counter() - start) * 1000
            if iteration >= 3:
                latency["end_to_end_ms"].append(elapsed)
                latency["prompt_ms"].append(result["inference_latency_ms"])
        mask, pred = capture_reference(ref, target, refs, masks)
        if not (postprocess(pred, target.shape) == mask).all():
            raise ValueError(f"raw pred 重建的 mask 與 backend 不符：{case['id']}")
        save_result(OUTPUT / f"torch-{precision}", case, mask, pred, latency)


if __name__ == "__main__":
    main()
