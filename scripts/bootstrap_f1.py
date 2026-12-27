"""Bootstrap confidence interval for cracked-class precision / recall / F1, resampling whole photos (CPU, numpy).

Patches of one photo are correlated, so resampling patches would understate the uncertainty. This script groups
the per-patch scores from `evaluate.py --save-scores` by source photo and resamples photos with replacement,
within each surface (decks / pavements / walls keep their photo counts), then reports percentile intervals.

File names come from prepare_data.py: `<surface>_<photo>-<patch>.jpg`.

Usage:
    python scripts/bootstrap_f1.py runs/baseline_grouped/test_scores.csv
    python scripts/bootstrap_f1.py test_scores.csv --threshold 0.07 --n 2000 --out ci.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict

import numpy as np

PHOTO_RE = re.compile(r"^(?P<surface>[a-z]+)_(?P<photo>[^-]+)-\d+(?:_\d+)?(?:_dup\d+)?$")  # see prepare_data.py


def load(path: str, threshold: float):
    """Return {surface: [(tp, fp, fn) per photo]}."""
    per_photo = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            stem = row["file"].rsplit(".", 1)[0]
            m = PHOTO_RE.match(stem)
            if not m:
                raise SystemExit(f"cannot read surface/photo from {row['file']}")
            pos = row["label"] == "cracked"
            pred = float(row["p_cracked"]) >= threshold
            per_photo[(m["surface"], m["photo"])] += (pos and pred, pred and not pos, pos and not pred)
    by_surface = defaultdict(list)
    for (surface, _), c in sorted(per_photo.items()):
        by_surface[surface].append(c)
    return {s: np.stack(v) for s, v in by_surface.items()}


def prf(c: np.ndarray) -> tuple[float, float, float]:
    tp, fp, fn = c
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def bootstrap(by_surface: dict, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((n, 3))
    for i in range(n):
        total = sum(c[rng.integers(0, len(c), len(c))].sum(axis=0) for c in by_surface.values())
        out[i] = prf(total)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", help="CSV from evaluate.py --save-scores")
    ap.add_argument("--threshold", type=float, default=0.5, help="P(cracked) cut-off (0.5 = argmax)")
    ap.add_argument("--n", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", type=float, default=0.95)
    ap.add_argument("--out", help="optional JSON file")
    args = ap.parse_args()

    by_surface = load(args.scores, args.threshold)
    point = prf(sum(c.sum(axis=0) for c in by_surface.values()))
    samples = bootstrap(by_surface, args.n, args.seed)
    lo, hi = np.quantile(samples, [(1 - args.level) / 2, (1 + args.level) / 2], axis=0)

    photos = {s: len(c) for s, c in by_surface.items()}
    print(f"photos per surface: {photos} (total {sum(photos.values())}); threshold {args.threshold}; "
          f"{args.n} resamples")
    result = {"threshold": args.threshold, "n": args.n, "level": args.level, "photos": photos}
    for j, name in enumerate(("precision", "recall", "f1")):
        print(f"  {name:9s} {point[j]:.3f}  {args.level:.0%} CI [{lo[j]:.3f}, {hi[j]:.3f}]  (sd {samples[:, j].std():.3f})")
        result[name] = {"point": point[j], "lo": lo[j], "hi": hi[j], "sd": samples[:, j].std()}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
