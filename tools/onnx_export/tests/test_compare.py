import numpy as np
import pytest


def test_mask_agreement_and_iou():
    from compare import agreement, iou

    reference = np.array([[True, True], [False, False]])
    observed = np.array([[True, False], [True, False]])
    assert agreement(observed, reference) == 0.5
    assert iou(observed, reference) == pytest.approx(1 / 3)
    empty = np.zeros((2, 2), dtype=bool)
    assert iou(empty, empty) == 1
    assert iou(empty, reference) == 0
    with pytest.raises(ValueError):
        agreement(empty, reference[:, :1])


def test_raw_absolute_difference():
    from compare import prediction_error

    assert prediction_error(np.array([-2, 3, 0], dtype=np.float32),
                            np.array([1, 1, 0], dtype=np.float32)) == pytest.approx((3, 5 / 3))


def test_rust_preproc_compares_raw_rgb_and_mask_pixels(tmp_path):
    from compare import check_preproc

    target = np.zeros((2, 2, 3), dtype=np.uint8)
    ref = np.full_like(target, 123)
    mask = np.zeros((2, 2), dtype=np.uint8)
    rust_target = target.copy()
    rust_target[0, 1] = (1, 2, 3)
    rust_mask = mask.copy()
    rust_mask[1, 0] = 255
    rust_target.tofile(tmp_path / "target.rgb")
    ref.tofile(tmp_path / "ref-0.rgb")
    rust_mask.tofile(tmp_path / "mask-0.u8")

    assert check_preproc(tmp_path, (target, [ref], [mask])) == {
        "target.rgb": 1,
        "ref-0.rgb": 0,
        "mask-0.u8": 1,
    }


def test_rust_comparison_can_use_archived_run(tmp_path, monkeypatch):
    import compare

    output = tmp_path / "output"
    archive = tmp_path / "archive"
    monkeypatch.setattr(compare, "OUTPUT", output)
    assert compare.result_path("rust-cuda", "case", archive) == archive / "rust-cuda/case"
    assert compare.result_path("ort-py", "case", archive) == output / "ort-py/case"
    assert compare.result_path("rust-cuda", "case", None) == output / "rust-cuda/case"


def test_summary_documents_latency_boundaries_and_comparability():
    from pathlib import Path

    from compare import markdown

    summary = markdown({"hmbb": {"variants": {}}}, {}, {}, {}, Path("/ws/output"))
    assert "## 延遲計時範圍" in summary
    for detail in (
        "`SegGPTBackend.infer()`", "`service.prompt()`", "GPU 同步",
        "`inputs()`", "`session.run()`", "H2D/D2H", "`postprocess()`",
        "同一實作", "不可直接當作模型速度差",
    ):
        assert detail in summary


def test_workspace_location_can_be_set_independently_of_checkout(tmp_path, monkeypatch):
    from common import workspace_root

    checkout = tmp_path / ".worktrees" / "checkout"
    (tmp_path / "data/testset").mkdir(parents=True)
    monkeypatch.delenv("SEGGPT_WORKSPACE", raising=False)
    assert workspace_root(checkout) == tmp_path
    independent_checkout = tmp_path / "another" / "folder" / "checkout"
    monkeypatch.setenv("SEGGPT_WORKSPACE", str(tmp_path))
    assert workspace_root(independent_checkout) == tmp_path


def test_summary_labels_unverified_n8_latency_in_the_sweep_table():
    from pathlib import Path

    from compare import markdown

    stats = {"median_ms": {"prompt_ms": 1950, "end_to_end_ms": 2322}, "max_pred_abs": 0.1}
    sweep = {4: {"torch-tf32": stats}, 8: {"torch-tf32": stats}}
    summary = markdown({"hmbb": {"variants": {}}}, {}, sweep, {}, Path("/ws/output"),
                       unverified_sweep=("torch-tf32:8",))
    assert "| 4 | torch-tf32 | 1950 | — | 2322 |" in summary
    assert "| 8 | torch-tf32 | 1950（不可信） | — | 2322（不可信） |" in summary
