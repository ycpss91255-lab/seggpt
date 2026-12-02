import numpy as np
import torch

import torch_model  # 載入工具專用的模型相依設定。


def test_captured_raw_prediction_reconstructs_backend_mask(tmp_path, monkeypatch):
    from common import postprocess
    from seggpt.api import SegGPTBackend
    from seggpt.runtime.services import seggpt_service
    from seggpt.runtime.services.seggpt_model import SegGPT
    from torch_ref import capture_reference

    monkeypatch.setattr(seggpt_service, "torch_use_cuda", lambda: "cpu")
    torch.manual_seed(0)
    config = tmp_path / "model.yaml"
    config.write_text(
        "img_size: [64, 32]\nembed_dim: 16\nnum_heads: 2\ndecoder_embed_dim: 8\n"
    )
    model = SegGPT(img_size=(64, 32), embed_dim=16, num_heads=2, decoder_embed_dim=8)
    checkpoint = tmp_path / "weights.pth"
    torch.save({"model": model.state_dict()}, checkpoint)
    reference = SegGPTBackend(checkpoint, config)
    rng = np.random.default_rng(0)
    target = rng.integers(0, 256, (47, 53, 3), dtype=np.uint8)
    ref = rng.integers(0, 256, (29, 31, 3), dtype=np.uint8)
    mask = rng.integers(0, 2, (29, 31), dtype=np.uint8) * 255

    result, pred = capture_reference(reference, target, [ref], [mask])

    assert pred.shape == (1, 3, 32, 32)
    assert pred.dtype == np.float32
    assert result.dtype == np.bool_
    assert result.any() and not result.all()
    np.testing.assert_array_equal(postprocess(pred, target.shape), result)


def test_fp32_reference_disables_cudnn_tf32(monkeypatch):
    from torch_ref import configure_reference_precision

    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
    configure_reference_precision("fp32")
    assert not torch.backends.cudnn.allow_tf32
    configure_reference_precision("tf32")
    assert torch.backends.cudnn.allow_tf32


def test_can_select_one_prompt_count_for_sweep(monkeypatch):
    import torch_ref

    small = {"id": "sweep-n1", "refs": [{}]}
    large = {"id": "sweep-n8", "refs": [{}] * 8}
    monkeypatch.setattr(torch_ref, "cases", lambda sweep: [small, large])
    assert torch_ref.reference_cases(sweep=True, n=8) == [large]
    assert torch_ref.reference_cases(sweep=True, n=None) == [small, large]
