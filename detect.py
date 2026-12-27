"""Find cracks in large surface photos or videos with the SDNET2018 patch classifier.

The image is covered by overlapping tiles (256 px, stride 128 by default), each tile is classified, and the
scores are stitched into a heatmap. Writes, per input:
    <out>/<name>_overlay.jpg   heatmap over the image, boxes around flagged regions
    <out>/<name>.json          tile scores, regions, flagged area, backend, timings
Videos: every --every-th frame is analysed; <out>/<name>_overlay.mp4 plus one JSON with a row per analysed frame.

--scale resizes the input first. The model only knows the scale of SDNET2018's patches, so a photo taken much
closer to the surface (cracks look wider) needs --scale < 1, and one taken from farther away needs --scale > 1.

Examples:
    python detect.py --input wall.jpg --weights best.onnx
    python detect.py --input photos/ --weights runs/baseline_grouped/weights/best.pt --profile sensitive
    python detect.py --input clip.mp4 --weights best.engine --device 0 --every 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))  # until v0.4 adds packaging

import cv2  # noqa: E402

from crackdet.detector import Detector, profile_threshold  # noqa: E402
from crackdet.regions import overlay  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def run_image(det: Detector, path: Path, out: Path, save_tiles: bool) -> dict:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read image {path}")
    res = det.detect(img)
    cv2.imwrite(str(out / f"{path.stem}_overlay.jpg"), overlay(img, res["heatmap"], det.threshold, res["regions"]))
    report = {"input": str(path), **res["report"]}
    if not save_tiles:
        report.pop("tiles")
    (out / f"{path.stem}.json").write_text(json.dumps(report, indent=2))
    return report


def run_video(det: Detector, path: Path, out: Path, every: int) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer, last, frames, i = None, None, [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0:
            res = det.detect(frame)
            last = (res["heatmap"], res["regions"])
            r = res["report"]
            frames.append({"frame": i, "time_s": round(i / fps, 3), "flagged_area_pct": r["flagged_area_pct"],
                           "max_score": r["max_score"], "regions": r["regions"], "timings_ms": r["timings_ms"]})
        annotated = overlay(frame, last[0], det.threshold, last[1])  # in between, reuse the last analysis
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(out / f"{path.stem}_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(annotated)
        i += 1
    cap.release()
    if writer is not None:
        writer.release()
    report = {"input": str(path), "backend": det.backend, "weights": str(det.weights), "threshold": det.threshold,
              "tile": det.tile, "stride": det.stride, "scale": det.scale, "every": every, "frames_total": i,
              "frames": frames}
    (out / f"{path.stem}.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, required=True, help="image, video, or folder of images/videos")
    ap.add_argument("--weights", type=Path, required=True, help=".pt, .onnx or .engine")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--scale", type=float, default=1.0, help="resize factor applied before tiling")
    ap.add_argument("--imgsz", type=int, default=224, help="model input size (as trained)")
    ap.add_argument("--profile", choices=("default", "sensitive"), default="default",
                    help="default: threshold 0.5 (argmax); sensitive: high-recall threshold from threshold.json")
    ap.add_argument("--threshold", type=float, help="explicit P(cracked) threshold; overrides --profile")
    ap.add_argument("--threshold-json", type=Path, help="threshold.json for --profile sensitive")
    ap.add_argument("--min-area", type=int, default=0, help="drop regions smaller than this many pixels")
    ap.add_argument("--batch", type=int, default=64, help="tiles per model call")
    ap.add_argument("--preprocess", choices=("fast", "ultralytics"), default="fast",
                    help="fast: batched on the model's device; ultralytics: YOLO.predict per tile (reference)")
    ap.add_argument("--device", default=None, help="e.g. cpu, 0")
    ap.add_argument("--every", type=int, default=10, help="video: analyse every N-th frame")
    ap.add_argument("--save-tiles", action="store_true", help="include every tile's score in the JSON")
    args = ap.parse_args()

    if args.scale <= 0 or args.every < 1:
        ap.error("--scale must be > 0 and --every >= 1")
    threshold = args.threshold if args.threshold is not None else \
        profile_threshold(args.weights, args.profile, args.threshold_json)

    if args.input.is_dir():
        inputs = sorted(p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS)
    elif args.input.exists():
        inputs = [args.input]
    else:
        raise SystemExit(f"{args.input} does not exist")
    if not inputs:
        raise SystemExit(f"no images or videos in {args.input}")
    args.out.mkdir(parents=True, exist_ok=True)

    det = Detector(args.weights, imgsz=args.imgsz, device=args.device, batch=args.batch, tile=args.tile,
                   stride=args.stride, scale=args.scale, threshold=threshold, min_area=args.min_area,
                   preprocess=args.preprocess)
    print(f"{det.backend} ({args.preprocess} preprocessing) | threshold {threshold:.3f} | tile {args.tile} stride {args.stride} scale {args.scale} "
          f"| warm-up {det.warmup_ms:.0f} ms")
    for path in inputs:
        if path.suffix.lower() in VIDEO_EXTS:
            r = run_video(det, path, args.out, args.every)
            print(f"{path.name}: {len(r['frames'])}/{r['frames_total']} frames analysed -> {args.out}")
        else:
            r = run_image(det, path, args.out, args.save_tiles)
            t = r["timings_ms"]
            print(f"{path.name}: {r['n_tiles']} tiles, {r['flagged_tiles']} flagged, "
                  f"{r['flagged_area_pct']:.1f}% area, {len(r['regions'])} regions, "
                  f"{t['total']:.0f} ms ({t['inference']:.0f} ms model) -> {args.out}")


if __name__ == "__main__":
    main()
