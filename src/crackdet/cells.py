"""Cell-level scoring against hand-marked cracks.

Labels come from tools/label_cells.html: the photo is divided into CELL x CELL pixel cells (edge cells may be
smaller) and a person marks every cell a visible crack passes through. The detector's heatmap (P(cracked),
original image size) is averaged over each cell, so detections at any `--scale` are compared on the same grid.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CELL = 128  # must match tools/label_cells.html


def load_labels(path: str | Path) -> dict:
    """Read a .cells.json file. Returns the dict plus `mask`, a rows x cols bool array (True = cracked)."""
    d = json.loads(Path(path).read_text())
    rows, cols = d["rows"], d["cols"]
    if rows != -(-d["height"] // d["cell"]) or cols != -(-d["width"] // d["cell"]):
        raise ValueError(f"{path}: rows/cols do not match the image size and cell size")
    mask = np.zeros((rows, cols), bool)
    for r, c in d["cracked"]:
        mask[r, c] = True
    d["mask"] = mask
    return d


def cell_scores(heatmap: np.ndarray, cell: int = CELL) -> np.ndarray:
    """Mean heatmap value of each cell (rows x cols, edge cells cover what is left of the image)."""
    h, w = heatmap.shape
    rows, cols = -(-h // cell), -(-w // cell)
    padded = np.full((rows * cell, cols * cell), np.nan, np.float64)
    padded[:h, :w] = heatmap
    return np.nanmean(padded.reshape(rows, cell, cols, cell), axis=(1, 3))


def counts(scores: np.ndarray, mask: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    return {"tp": int((pred & mask).sum()), "fp": int((pred & ~mask).sum()), "fn": int((~pred & mask).sum()),
            "tn": int((~pred & ~mask).sum())}


def prf(c: dict) -> dict:
    """Precision, recall and F1 from counts; None where undefined (no predictions or no positives)."""
    p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else None
    r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"precision": p, "recall": r, "f1": f}


def average_precision(scores: np.ndarray, mask: np.ndarray) -> float | None:
    """Threshold-free ranking quality: mean precision at each true cell, cells sorted by score (ties broken
    pessimistically, negatives first). None if there are no cracked cells."""
    s, m = np.asarray(scores, float).ravel(), np.asarray(mask, bool).ravel()
    if not m.any():
        return None
    order = np.lexsort((m, -s))  # by score descending; at equal score negatives (False) first
    hits = m[order]
    prec_at = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(prec_at[hits].mean())
