"""CornerDetector.select_by: aturan memilih antara sudut DocAligner dan poligon kontur ("area" bawaan vs "mask_iou"), dengan model palsu."""
import numpy as np
import pytest

import idcard_extractor.image_alignment.corner_model as cm
from idcard_extractor.image_alignment import CornerDetector

IMG = np.zeros((100, 100, 3), np.uint8)
MASK = np.zeros((100, 100), np.uint8)
MASK[20:80, 20:80] = 255                                              # kartu persegi, kontur tepat (20,20)-(79,79)
CONTOUR = np.array([[20, 20], [79, 20], [79, 79], [20, 79]], dtype=np.float32)
OVERSHOOT = np.array([[10, 10], [90, 10], [90, 90], [10, 90]], dtype=np.float32)   # lebih luas daripada kontur, tidak cocok dengan mask


class FakeCornerModel:
    corners = OVERSHOOT

    def __init__(self, *a, **kw):
        self.device = "cpu"

    def __call__(self, image):
        return np.array(self.corners, dtype=np.float32)


@pytest.fixture
def detector(monkeypatch):
    monkeypatch.setattr(cm, "CornerModel", FakeCornerModel)
    return lambda **kw: CornerDetector(**kw)


def test_default_is_area_rule_and_keeps_the_larger_docaligner_quad(detector):
    out = detector().detect_corners(IMG, MASK)
    assert np.allclose(out, OVERSHOOT)                                # luas DocAligner lebih besar -> dipertahankan (perilaku tesis)


def test_mask_iou_prefers_the_quad_that_matches_the_mask(detector):
    out = detector(select_by="mask_iou").detect_corners(IMG, MASK)
    assert np.allclose(out, CONTOUR)


def test_per_call_override_in_both_directions(detector, monkeypatch):
    assert np.allclose(detector().detect_corners(IMG, MASK, select_by="mask_iou"), CONTOUR)
    assert np.allclose(detector(select_by="mask_iou").detect_corners(IMG, MASK, select_by="area"), OVERSHOOT)


def test_docaligner_quad_matching_the_mask_is_kept(detector, monkeypatch):
    monkeypatch.setattr(FakeCornerModel, "corners", CONTOUR)
    out = detector(select_by="mask_iou").detect_corners(IMG, MASK)
    assert np.allclose(out, CONTOUR)                                  # seri: sudut DocAligner dipertahankan


def test_fewer_than_four_docaligner_points_use_the_contour_in_both_modes(detector, monkeypatch):
    monkeypatch.setattr(FakeCornerModel, "corners", OVERSHOOT[:3])
    for mode in ("area", "mask_iou"):
        assert np.allclose(detector(select_by=mode).detect_corners(IMG, MASK), CONTOUR)


def test_without_mask_the_docaligner_corners_are_returned_in_both_modes(detector):
    for mode in ("area", "mask_iou"):
        assert np.allclose(detector(select_by=mode).detect_corners(IMG), OVERSHOOT)


@pytest.mark.parametrize("bad", ["luas", "", None, 1])
def test_select_by_is_validated(detector, bad):
    with pytest.raises(ValueError, match="select_by"):
        detector(select_by=bad)
    with pytest.raises(ValueError, match="select_by"):
        detector().detect_corners(IMG, MASK, select_by="iou" if bad is None else bad)
