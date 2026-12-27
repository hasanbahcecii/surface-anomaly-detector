"""Score detect.py's heatmaps against hand-marked crack cells, for several --scale values.

Labels: assets/labels/<photo stem>.cells.json, made with tools/label_cells.html (128 px cells of the original
photo; a cell is cracked if a visible crack passes through it). For every labelled photo and every scale, the
heatmap is averaged per cell and compared with the labels:
    precision / recall / F1 at each --thresholds value, and average precision (AP, threshold-free).
"pooled" sums the cells of all photos. Writes <out>/cells.csv, <out>/cells.json and, per photo and scale,
<out>/overlays/<stem>_s<scale>.jpg (heatmap overlay; labelled cells outlined in green).

    python scripts/eval_cells.py --weights runs/baseline_grouped/weights/best.pt --device 0
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from crackdet.cells import CELL, average_precision, cell_scores, counts, load_labels, prf  # noqa: E402
from crackdet.detector import Detector  # noqa: E402
from crackdet.regions import overlay  # noqa: E402


def outline_cells(img: np.ndarray, mask: np.ndarray, cell: int) -> np.ndarray:
    out = img.copy()
    for r, c in zip(*np.nonzero(mask)):
        cv2.rectangle(out, (int(c * cell), int(r * cell)), (int((c + 1) * cell) - 1, int((r + 1) * cell) - 1),
                      (0, 255, 0), 2)
    return out


def fmt(x) -> str:
    return "  -  " if x is None else f"{x:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--photos", type=Path, default=ROOT / "assets/photos")
    ap.add_argument("--labels", type=Path, default=ROOT / "assets/labels")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.5, 0.75, 1.0, 1.5, 2.0])
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.5])
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=Path("runs/cells"))
    ap.add_argument("--no-overlays", action="store_true")
    args = ap.parse_args()

    items = []
    for lab in sorted(args.labels.glob("*.cells.json")):
        d = load_labels(lab)
        photo = args.photos / d["image"]
        img = cv2.imread(str(photo), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"{lab.name}: cannot read {photo}")
        if img.shape[:2] != (d["height"], d["width"]):
            raise SystemExit(f"{lab.name}: labelled at {d['width']}x{d['height']}, photo is "
                             f"{img.shape[1]}x{img.shape[0]}")
        if d["cell"] != CELL:
            raise SystemExit(f"{lab.name}: cell {d['cell']} != {CELL}")
        items.append((photo.stem, img, d["mask"]))
        print(f"{photo.name}: {d['mask'].size} cells, {int(d['mask'].sum())} marked cracked")
    if not items:
        raise SystemExit(f"no *.cells.json in {args.labels}")

    (args.out / "overlays").mkdir(parents=True, exist_ok=True)
    det = Detector(args.weights, imgsz=args.imgsz, device=args.device, batch=args.batch,
                   threshold=args.thresholds[0])
    rows, per = [], {}  # per[(scale)] -> list of (scores, mask)
    for scale in args.scales:
        det.scale = scale
        per[scale] = []
        for stem, img, mask in items:
            res = det.detect(img)
            s = cell_scores(res["heatmap"], CELL)
            per[scale].append((s, mask))
            ap_ = average_precision(s, mask)
            for t in args.thresholds:
                c = counts(s, mask, t)
                rows.append({"photo": stem, "scale": scale, "threshold": t, **c, **prf(c), "ap": ap_,
                             "n_tiles": res["report"]["n_tiles"]})
            if not args.no_overlays:
                ov = overlay(img, res["heatmap"], args.thresholds[0], res["regions"])
                cv2.imwrite(str(args.out / "overlays" / f"{stem}_s{scale:g}.jpg"), outline_cells(ov, mask, CELL))
        s_all = np.concatenate([s.ravel() for s, _ in per[scale]])
        m_all = np.concatenate([m.ravel() for _, m in per[scale]])
        for t in args.thresholds:
            c = counts(s_all, m_all, t)
            rows.append({"photo": "pooled", "scale": scale, "threshold": t, **c, **prf(c),
                         "ap": average_precision(s_all, m_all), "n_tiles": None})

    with open(args.out / "cells.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out / "cells.json").write_text(json.dumps({"weights": str(args.weights), "cell": CELL,
                                                     "scales": args.scales, "thresholds": args.thresholds,
                                                     "rows": rows}, indent=1))

    for t in args.thresholds:
        print(f"\nthreshold {t:g}: precision / recall / F1, and AP (threshold-free)")
        print(f"{'photo':<16}{'scale':>6}{'P':>7}{'R':>7}{'F1':>7}{'AP':>7}{'tiles':>7}")
        for r in rows:
            if r["threshold"] == t:
                print(f"{r['photo']:<16}{r['scale']:>6g}{fmt(r['precision']):>7}{fmt(r['recall']):>7}"
                      f"{fmt(r['f1']):>7}{fmt(r['ap']):>7}{r['n_tiles'] or '':>7}")
    print("\nbest scale by AP:")
    for stem in [i[0] for i in items] + ["pooled"]:
        cand = [r for r in rows if r["photo"] == stem and r["threshold"] == args.thresholds[0] and r["ap"] is not None]
        if cand:
            b = max(cand, key=lambda r: r["ap"])
            ap1 = next((r["ap"] for r in cand if r["scale"] == 1.0), None)
            print(f"  {stem:<16} scale {b['scale']:g}  AP {b['ap']:.3f}  (scale 1: {fmt(ap1)})")
    print(f"\n-> {args.out}/cells.csv, cells.json, overlays/")


if __name__ == "__main__":
    main()
