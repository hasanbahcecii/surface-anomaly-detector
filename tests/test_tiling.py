import numpy as np
import pytest

from crackdet.tiling import make_grid, pad, stitch, tiles


@pytest.mark.parametrize("h,w,tile,stride", [
    (256, 256, 256, 128), (1000, 750, 256, 128), (3456, 4608, 256, 128), (100, 40, 256, 128),
    (257, 513, 256, 256), (300, 300, 224, 100), (5, 7, 4, 1),
])
def test_grid_covers_image_exactly(h, w, tile, stride):
    g = make_grid(h, w, tile, stride)
    assert g.padded_height >= h and g.padded_width >= w
    assert (g.padded_height - tile) % stride == 0 and (g.padded_width - tile) % stride == 0
    assert g.ys[0] == 0 and g.ys[-1] + tile == g.padded_height
    assert g.xs[0] == 0 and g.xs[-1] + tile == g.padded_width
    assert all(b - a == stride for a, b in zip(g.ys, g.ys[1:]))
    # padding is less than one stride (or what is needed to reach one tile)
    assert g.padded_height - max(h, tile) < stride and g.padded_width - max(w, tile) < stride
    cover = np.zeros((g.padded_height, g.padded_width), int)
    for y, x in g.origins():
        cover[y:y + tile, x:x + tile] += 1
    assert cover[:h, :w].min() >= 1


def test_bad_arguments():
    with pytest.raises(ValueError):
        make_grid(0, 10)
    with pytest.raises(ValueError):
        make_grid(10, 10, tile=8, stride=9)
    with pytest.raises(ValueError):
        stitch([0.5], make_grid(600, 600))


def test_tiles_are_exact_slices_and_keep_channels():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (700, 900, 3), dtype=np.uint8)
    g = make_grid(*img.shape[:2], 256, 128)
    t = tiles(img, g)
    assert t.shape == (g.n_tiles, 256, 256, 3) and t.dtype == np.uint8
    for k, (y, x) in enumerate(g.origins()):
        h, w = min(256, 700 - y), min(256, 900 - x)  # the part inside the original image is untouched
        np.testing.assert_array_equal(t[k, :h, :w], img[y:y + h, x:x + w])


def test_padding_reflects_and_small_images_work():
    img = np.arange(12, dtype=np.uint8).reshape(3, 4)
    g = make_grid(3, 4, tile=4, stride=2)
    p = pad(img, g)
    assert p.shape == (4, 4)
    np.testing.assert_array_equal(p[3], img[1])  # reflect: row 3 mirrors row 1
    one = np.full((1, 1), 7, np.uint8)
    assert tiles(one, make_grid(1, 1, 4, 2)).min() == 7


def test_stitch_constant_and_crop():
    g = make_grid(500, 333, 256, 128)
    heat = stitch(np.full(g.n_tiles, 0.3), g)
    assert heat.shape == (500, 333) and heat.dtype == np.float32
    np.testing.assert_allclose(heat, 0.3, rtol=1e-6)


def test_stitch_is_mean_of_covering_tiles():
    g = make_grid(512, 512, 256, 128)  # 3x3 tiles
    scores = np.arange(g.n_tiles, dtype=float)
    heat = stitch(scores, g)
    for py, px in [(0, 0), (200, 300), (511, 511), (130, 10)]:
        covering = [s for s, (y, x) in zip(scores, g.origins()) if y <= py < y + 256 and x <= px < x + 256]
        assert heat[py, px] == pytest.approx(np.mean(covering))


def test_synthetic_crack_lands_in_the_right_tiles():
    """A stub model that scores a tile by whether it contains dark crack pixels must light up exactly the
    tiles over the crack, and the stitched heatmap must peak on the crack."""
    img = np.full((1200, 1600, 3), 200, np.uint8)
    img[700:705, 900:1300] = 20  # horizontal crack, rows 700-704, cols 900-1299
    g = make_grid(*img.shape[:2], 256, 128)
    t = tiles(img, g)
    scores = np.array([float((tile < 50).any()) for tile in t])

    expected = [y <= 704 and y + 256 > 700 and x <= 1299 and x + 256 > 900 for y, x in g.origins()]
    np.testing.assert_array_equal(scores.astype(bool), expected)

    heat = stitch(scores, g)
    assert heat[702, 1100] == 1.0                      # on the crack: every covering tile fired
    assert heat[100, 100] == 0.0 and heat[1150, 200] == 0.0   # far away: nothing
    ys, xs = np.nonzero(heat == 1.0)
    assert ys.min() <= 700 and ys.max() >= 704 and xs.min() <= 900 and xs.max() >= 1299
