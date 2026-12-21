import numpy as np
import pytest

from core.roi_manager import DEFAULT_ROI, FULL_FRAME, RectROI


def test_default_roi():
    roi = RectROI()
    assert roi.to_list() == list(DEFAULT_ROI)
    assert RectROI(*FULL_FRAME).to_list() == [0.0, 0.0, 1.0, 1.0]


def test_roi_normalizes_and_clamps():
    roi = RectROI(0.9, 1.2, 0.1, -0.2)
    assert roi.to_list() == pytest.approx([0.1, 0.0, 0.9, 1.0])


def test_roi_rejects_empty_area():
    with pytest.raises(ValueError):
        RectROI(0.5, 0.2, 0.5, 0.8)
    with pytest.raises(ValueError):
        RectROI(0.5, 0.2, 0.8, 0.2)


def test_roi_pixels_and_crop():
    image = np.arange(100 * 200, dtype=np.uint8).reshape(100, 200)
    roi = RectROI(0.1, 0.2, 0.6, 0.8)
    assert roi.slice_bounds(200, 100) == (20, 20, 120, 80)
    assert roi.to_pixels(200, 100) == (20, 20, 100, 60)
    cropped = roi.crop(image)
    assert cropped.shape == (60, 100)
    assert np.array_equal(cropped, image[20:80, 20:120])


def test_roi_tiny_region_keeps_at_least_one_pixel():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    roi = RectROI(0.01, 0.01, 0.02, 0.02)
    cropped = roi.crop(image)
    assert cropped.shape[0] >= 1 and cropped.shape[1] >= 1


def test_roi_serialization():
    roi = RectROI(0.08, 0.05, 0.92, 0.95)
    assert RectROI.from_dict(roi.to_dict()) == roi
    assert RectROI.from_dict(roi.to_list()) == roi
    assert RectROI.from_dict(roi) == roi
    with pytest.raises(ValueError):
        RectROI.from_dict([0.1, 0.2])
    with pytest.raises(ValueError):
        RectROI.from_dict({"x1": 0.1})
