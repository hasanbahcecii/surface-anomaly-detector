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
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crackdet.metrics import bootstrap, load_photo_counts, prf_counts  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", help="CSV from evaluate.py --save-scores")
    ap.add_argument("--threshold", type=float, default=0.5, help="P(cracked) cut-off (0.5 = argmax)")
    ap.add_argument("--n", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", type=float, default=0.95)
    ap.add_argument("--out", help="optional JSON file")
    args = ap.parse_args()

    by_surface = load_photo_counts(args.scores, args.threshold)
    point = prf_counts(sum(c.sum(axis=0) for c in by_surface.values()))
    samples = bootstrap(by_surface, args.n, args.seed)
    lo, hi = np.quantile(samples, [(1 - args.level) / 2, (1 + args.level) / 2], axis=0)

    photos = {s: len(c) for s, c in by_surface.items()}
    print(f"photos per surface: {photos} (total {sum(photos.values())}); threshold {args.threshold}; "
          f"{args.n} resamples")
    result = {"threshold": args.threshold, "n": args.n, "level": args.level, "photos": photos}
    for j, name in enumerate(("precision", "recall", "f1")):
        print(f"  {name:9s} {point[j]:.3f}  {args.level:.0%} CI [{lo[j]:.3f}, {hi[j]:.3f}]  "
              f"(sd {samples[:, j].std():.3f})")
        result[name] = {"point": point[j], "lo": lo[j], "hi": hi[j], "sd": samples[:, j].std()}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
