import pytest
import torch


@pytest.mark.parametrize(("n", "merge"), [(1, -1), (2, 0)])
def test_wrapper_contract(n, merge):
    from export_onnx import Inference

    class Model(torch.nn.Module):
        def forward(self, images, masks, bool_masked_pos, seg_type, merge_between_batch):
            assert bool_masked_pos.dtype == torch.bool
            assert bool_masked_pos.shape == (1, 1568)
            assert not bool_masked_pos[:, :784].any()
            assert bool_masked_pos[:, 784:].all()
            torch.testing.assert_close(seg_type, torch.ones((n, 1), dtype=torch.uint8))
            assert merge_between_batch == merge
            return images + masks, None

        def unpatchify(self, pred):
            return pred

    images = torch.zeros(n, 3, 896, 448)
    masks = torch.ones_like(images)
    pred = Inference(Model(), n)(images, masks)
    torch.testing.assert_close(pred, torch.ones(1, 3, 448, 448))


@pytest.mark.parametrize(("n", "merge"), [(1, -1), (2, 0)])
def test_wrapper_matches_small_seggpt_on_cpu(n, merge):
    from export_onnx import Inference
    from seggpt.runtime.services.seggpt_model import SegGPT

    torch.manual_seed(0)
    model = SegGPT(img_size=(64, 32), embed_dim=16, num_heads=2,
                   decoder_embed_dim=8, use_rel_pos=True).eval()
    images = torch.rand(n, 3, 64, 32)
    masks = torch.rand_like(images)
    masked = torch.tensor([[False] * 4 + [True] * 4])
    seg_type = torch.ones(n, 1, dtype=torch.uint8)
    with torch.no_grad():
        patches, _ = model(images, masks, masked, seg_type, merge)
        expected = model.unpatchify(patches)[:1, :, 32:]
        actual = Inference(model, n, side=32)(images, masks)
    torch.testing.assert_close(actual, expected)
