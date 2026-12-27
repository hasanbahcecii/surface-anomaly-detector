"""Cracked-class metrics: threshold sweep and choice (tune_threshold.py), bootstrap over photos (bootstrap_f1.py)."""

from __future__ import annotations

import csv
import re
from collections import defaultdict

import numpy as np

GRID = np.round(np.arange(0.01, 1.0, 0.005), 3)


def metrics_at(y_pos: np.ndarray, scores: np.ndarray, t: float) -> dict[str, float]:
    pred = scores >= t
    tp = int(np.sum(pred & y_pos))
    fp = int(np.sum(pred & ~y_pos))
    fn = int(np.sum(~pred & y_pos))
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": float(t), "precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def sweep(y_pos: np.ndarray, scores: np.ndarray) -> list[dict[str, float]]:
    return [metrics_at(y_pos, scores, t) for t in GRID]


def pick_f1(curve: list[dict[str, float]]) -> float:
    return max(curve, key=lambda m: (m["f1"], m["threshold"]))["threshold"]


def pick_recall(curve: list[dict[str, float]], target: float) -> float:
    ok = [m for m in curve if m["recall"] >= target]
    if not ok:  # unreachable target: fall back to the most permissive threshold
        return float(GRID[0])
    return max(ok, key=lambda m: (m["precision"], m["threshold"]))["threshold"]


# --- bootstrap over source photos ---------------------------------------------------------------------------

DEST_RE = re.compile(r"^(?P<surface>[a-z]+)_(?P<photo>[^-]+)-\d+(?:_\d+)?(?:_dup\d+)?$")  # prepare_data.py dest names


def load_photo_counts(path: str, threshold: float):
    """Return {surface: [(tp, fp, fn) per photo]}."""
    per_photo = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            stem = row["file"].rsplit(".", 1)[0]
            m = DEST_RE.match(stem)
            if not m:
                raise SystemExit(f"cannot read surface/photo from {row['file']}")
            pos = row["label"] == "cracked"
            pred = float(row["p_cracked"]) >= threshold
            per_photo[(m["surface"], m["photo"])] += (pos and pred, pred and not pos, pos and not pred)
    by_surface = defaultdict(list)
    for (surface, _), c in sorted(per_photo.items()):
        by_surface[surface].append(c)
    return {s: np.stack(v) for s, v in by_surface.items()}


def prf_counts(c: np.ndarray) -> tuple[float, float, float]:
    tp, fp, fn = c
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def bootstrap(by_surface: dict, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((n, 3))
    for i in range(n):
        total = sum(c[rng.integers(0, len(c), len(c))].sum(axis=0) for c in by_surface.values())
        out[i] = prf_counts(total)
    return out
