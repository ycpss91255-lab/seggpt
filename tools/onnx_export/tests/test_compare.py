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
