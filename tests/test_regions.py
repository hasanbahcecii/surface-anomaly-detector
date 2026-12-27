import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from crackdet.regions import find_regions, overlay  # noqa: E402


def test_two_blobs_give_two_boxes_largest_first():
    heat = np.zeros((300, 400), np.float32)
    heat[10:50, 20:120] = 0.9    # 40 x 100
    heat[200:220, 300:310] = 0.7  # 20 x 10
    heat[100:110, 100:110] = 0.3  # below threshold
    r = find_regions(heat, 0.5)
    boxes = [(b["x"], b["y"], b["w"], b["h"], b["area"]) for b in r]
    assert boxes == [(20, 10, 100, 40, 4000), (300, 200, 10, 20, 200)]
    assert r[0]["max_score"] == pytest.approx(0.9) and r[1]["mean_score"] == pytest.approx(0.7)
    assert find_regions(heat, 0.5, min_area=500) == r[:1]
    assert find_regions(heat, 0.95) == []


def test_overlay_leaves_unflagged_pixels_alone():
    img = np.full((100, 100, 3), 128, np.uint8)
    heat = np.zeros((100, 100), np.float32)
    heat[40:60, 40:60] = 1.0
    out = overlay(img, heat, 0.5, find_regions(heat, 0.5))
    assert out.shape == img.shape and out.dtype == np.uint8
    np.testing.assert_array_equal(out[:30, :30], img[:30, :30])
    assert (out[50, 50] != img[50, 50]).any()
