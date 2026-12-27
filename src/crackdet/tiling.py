"""Cut an image into overlapping square tiles and stitch per-tile scores back into a per-pixel heatmap.

The model only classifies 256x256 patches (SDNET2018's patch size). To localise cracks in a large photo, the
photo is covered by tiles of side `tile` every `stride` pixels. The bottom and right borders are padded (by
reflection) so that the tiles fit exactly; tile coordinates therefore stay in the original image's frame, and
padding is cropped away again after stitching. Each pixel's heatmap value is the mean score of all tiles that
cover it.

numpy only, so it can be tested without a model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    height: int          # original image size
    width: int
    padded_height: int   # after bottom/right padding
    padded_width: int
    tile: int
    stride: int
    ys: tuple[int, ...]  # top edge of each tile row
    xs: tuple[int, ...]  # left edge of each tile column

    @property
    def n_tiles(self) -> int:
        return len(self.ys) * len(self.xs)

    def origins(self) -> list[tuple[int, int]]:
        """(y, x) of every tile's top-left corner, row by row; the order used by tiles() and stitch()."""
        return [(y, x) for y in self.ys for x in self.xs]

    def boxes(self) -> list[tuple[int, int, int, int]]:
        """(x0, y0, x1, y1) of every tile, clipped to the original image (x1/y1 exclusive)."""
        return [(x, y, min(x + self.tile, self.width), min(y + self.tile, self.height)) for y, x in self.origins()]


def _padded(size: int, tile: int, stride: int) -> int:
    size = max(size, tile)
    rest = (size - tile) % stride
    return size + (stride - rest if rest else 0)


def make_grid(height: int, width: int, tile: int = 256, stride: int = 128) -> Grid:
    if height < 1 or width < 1:
        raise ValueError(f"empty image: {height}x{width}")
    if not 0 < stride <= tile:
        raise ValueError(f"stride must be in 1..tile, got stride={stride}, tile={tile}")
    ph, pw = _padded(height, tile, stride), _padded(width, tile, stride)
    return Grid(height, width, ph, pw, tile, stride,
                tuple(range(0, ph - tile + 1, stride)), tuple(range(0, pw - tile + 1, stride)))


def pad(image: np.ndarray, grid: Grid) -> np.ndarray:
    """Reflect-pad the bottom and right edges to the grid's padded size."""
    if image.shape[:2] != (grid.height, grid.width):
        raise ValueError(f"image is {image.shape[:2]}, grid expects {(grid.height, grid.width)}")
    extra = [(0, grid.padded_height - grid.height), (0, grid.padded_width - grid.width)]
    extra += [(0, 0)] * (image.ndim - 2)
    return np.pad(image, extra, mode="reflect" if min(grid.height, grid.width) > 1 else "edge")


def tiles(image: np.ndarray, grid: Grid) -> np.ndarray:
    """(n_tiles, tile, tile[, C]) array of tiles, in grid.origins() order."""
    padded = pad(image, grid)
    t = grid.tile
    return np.stack([padded[y:y + t, x:x + t] for y, x in grid.origins()])


def stitch(scores, grid: Grid) -> np.ndarray:
    """Per-pixel mean of the scores of all tiles covering the pixel, cropped to the original size (float32)."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (grid.n_tiles,):
        raise ValueError(f"expected {grid.n_tiles} scores, got shape {scores.shape}")
    total = np.zeros((grid.padded_height, grid.padded_width))
    count = np.zeros_like(total)
    t = grid.tile
    for s, (y, x) in zip(scores, grid.origins()):
        total[y:y + t, x:x + t] += s
        count[y:y + t, x:x + t] += 1
    return (total / count)[:grid.height, :grid.width].astype(np.float32)
