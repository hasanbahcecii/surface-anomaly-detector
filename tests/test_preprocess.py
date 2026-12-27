"""The fast path's batched resize must reproduce PIL's BILINEAR resize, which Ultralytics uses."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
TF = pytest.importorskip("torchvision.transforms.v2.functional")
Image = pytest.importorskip("PIL.Image")
from torchvision.transforms import InterpolationMode  # noqa: E402


@pytest.mark.parametrize("size", [224, 96])
def test_batched_uint8_resize_matches_pil(size):
    rng = np.random.default_rng(1)
    # textured tiles: smooth gradients plus noise and a dark line, like concrete with a crack
    yy, xx = np.mgrid[:256, :256]
    tiles = []
    for k in range(8):
        base = (120 + 60 * np.sin(xx / (9 + k)) * np.cos(yy / 13) + rng.normal(0, 12, (256, 256))).clip(0, 255)
        base[100 + k:104 + k, :] = 30
        tiles.append(np.stack([base, base * 0.9, base * 0.8], -1).astype(np.uint8))
    tiles = np.stack(tiles)
    pil = np.stack([np.array(Image.fromarray(t).resize((size, size), Image.BILINEAR)) for t in tiles]).astype(int)
    x = torch.from_numpy(tiles).permute(0, 3, 1, 2)
    fast = TF.resize(x, [size, size], interpolation=InterpolationMode.BILINEAR, antialias=True)
    diff = np.abs(fast.permute(0, 2, 3, 1).numpy().astype(int) - pil)
    assert diff.max() <= 2 and diff.mean() < 0.05
