"""Make the README demo GIF: each photo, then a cross-fade to detect.py's heatmap overlay.

Overlays come from `detect.py --input assets/photos ...` (`<out>/<stem>_overlay.jpg`); the GIF in docs/ was made
from notebook 07's PyTorch-GPU run (per-photo model, default threshold 0.5, --scale 1).

    python tools/make_demo_gif.py --overlays outputs --out docs/demo.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = [("1_bridge_close", "Bridge pier, close-up"), ("3_wall", "Plastered wall"),
           ("5_texture", "Cracked concrete (CC0 texture)")]


def fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Letterbox into w x h on a dark background."""
    k = min(w / img.shape[1], h / img.shape[0])
    small = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    canvas = np.full((h, w, 3), 24, np.uint8)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return canvas


def caption(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    bar = 34
    out[-bar:] = (out[-bar:] * 0.25).astype(np.uint8)
    cv2.putText(out, text, (12, out.shape[0] - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", type=Path, default=ROOT / "assets/photos")
    ap.add_argument("--overlays", type=Path, required=True, help="detect.py output folder")
    ap.add_argument("--out", type=Path, default=ROOT / "docs/demo.gif")
    ap.add_argument("--size", type=int, nargs=2, default=(640, 480), metavar=("W", "H"))
    ap.add_argument("--fade", type=int, default=5, help="cross-fade frames")
    args = ap.parse_args()

    w, h = args.size
    frames, durations = [], []
    for stem, label in DEFAULT:
        photo = fit(cv2.imread(str(args.photos / f"{stem}.jpg")), w, h)
        ov = fit(cv2.imread(str(args.overlays / f"{stem}_overlay.jpg")), w, h)
        a, b = caption(photo, f"{label}: photo"), caption(ov, f"{label}: P(cracked) heatmap, threshold 0.5")
        frames.append(a)
        durations.append(1200)
        for i in range(1, args.fade + 1):
            t = i / (args.fade + 1)
            frames.append(caption(cv2.addWeighted(photo, 1 - t, ov, t, 0), f"{label}: P(cracked) heatmap, "
                                                                            "threshold 0.5"))
            durations.append(80)
        frames.append(b)
        durations.append(2200)

    pil = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=128, method=Image.Quantize.MEDIANCUT,
                                                                         dither=Image.Dither.NONE) for f in frames]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pil[0].save(args.out, save_all=True, append_images=pil[1:], duration=durations, loop=0, optimize=True)
    print(f"{len(frames)} frames, {args.out.stat().st_size / 1e6:.2f} MB -> {args.out}")


if __name__ == "__main__":
    main()
