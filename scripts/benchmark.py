"""Latency and accuracy of one model across backends (PyTorch, ONNX Runtime, TensorRT).

For each weights file (.pt, .onnx, .engine) on one device:
  * latency: batch-1 predictions on the first --n images after --warmup runs.
    `infer` is the model call alone (Ultralytics' own timer); `e2e` is the whole
    predict() call per image, including image loading and preprocessing.
  * accuracy: cracked-class P/R/F1 on the whole split at argmax, plus the share of
    patches whose prediction matches the first weights file (the reference).

Usage:
    python scripts/benchmark.py --weights best.pt best.onnx best.engine --data data/processed --device 0
    python scripts/benchmark.py --weights best.pt best.onnx --data data/processed --device cpu --n 200
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
from evaluate import POSITIVE, load_split, predict_probs

BACKENDS = {".pt": "PyTorch", ".onnx": "ONNX Runtime", ".engine": "TensorRT"}


def cracked_metrics(y_true: np.ndarray, y_pred: np.ndarray, pos_idx: int) -> dict[str, float]:
    tp = int(np.sum((y_pred == pos_idx) & (y_true == pos_idx)))
    fp = int(np.sum((y_pred == pos_idx) & (y_true != pos_idx)))
    fn = int(np.sum((y_pred != pos_idx) & (y_true == pos_idx)))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "accuracy": float(np.mean(y_true == y_pred))}


def time_batch1(model, paths: list[str], imgsz: int, device: str) -> tuple[list[float], list[float]]:
    infer_ms, e2e_ms = [], []
    for p in paths:
        t0 = time.perf_counter()
        r = model.predict(p, imgsz=imgsz, device=device, verbose=False)[0]
        e2e_ms.append((time.perf_counter() - t0) * 1e3)
        infer_ms.append(r.speed["inference"])
    return infer_ms, e2e_ms


def providers(model) -> str | None:
    """ONNX Runtime silently falls back to CPU when CUDA is unusable; record what it really ran on."""
    session = getattr(getattr(model.predictor, "model", None), "session", None)
    return ",".join(session.get_providers()) if session is not None else None


def device_name(device: str) -> str:
    if device == "cpu":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
        return platform.processor() or platform.machine()
    import torch
    return torch.cuda.get_device_name(int(device))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, nargs="+", required=True, help="first one is the reference")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--device", default="0", help="GPU index or 'cpu'")
    ap.add_argument("--n", type=int, default=500, help="images timed per backend")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--batch", type=int, default=128, help="accuracy batch for .pt; exported models use 1")
    ap.add_argument("--out", type=Path, help="optional JSON file for the results")
    args = ap.parse_args()

    from ultralytics import YOLO

    rows, ref_pred, paths, y_true = [], None, None, None
    for w in args.weights:
        if w.suffix == ".engine" and args.device == "cpu":
            print(f"skip {w}: TensorRT needs a GPU")
            continue
        model = YOLO(str(w), task="classify")
        names = model.names
        pos_idx = next(i for i, n in names.items() if n == POSITIVE)
        if paths is None:
            paths, y_true = load_split(args.data / args.split, names)

        time_batch1(model, paths[:args.warmup], args.imgsz, args.device)
        infer_ms, e2e_ms = time_batch1(model, paths[args.warmup:args.warmup + args.n], args.imgsz, args.device)

        # The exports have a static batch of 1.
        batch = args.batch if w.suffix == ".pt" else 1
        probs = predict_probs(model, paths, args.imgsz, batch, device=args.device)
        y_pred = probs.argmax(axis=1)
        if ref_pred is None:
            ref_pred = y_pred

        row = {
            "weights": str(w),
            "backend": BACKENDS.get(w.suffix, w.suffix),
            "device": device_name(args.device),
            "providers": providers(model),
            "size_mb": round(w.stat().st_size / 1e6, 2),
            "infer_ms_median": float(np.median(infer_ms)),
            "infer_ms_p95": float(np.percentile(infer_ms, 95)),
            "e2e_ms_median": float(np.median(e2e_ms)),
            "fps_e2e": 1e3 / float(np.median(e2e_ms)),
            "agreement_with_ref": float(np.mean(y_pred == ref_pred)),
            **{f"cracked_{k}" if k != "accuracy" else k: v
               for k, v in cracked_metrics(y_true, y_pred, pos_idx).items()},
        }
        rows.append(row)
        print(f"{row['backend']:<13} infer {row['infer_ms_median']:.2f} ms (p95 {row['infer_ms_p95']:.2f}), "
              f"e2e {row['e2e_ms_median']:.2f} ms, F1 {row['cracked_f1']:.4f}, "
              f"agree {row['agreement_with_ref']:.4f}" + (f", {row['providers']}" if row["providers"] else ""))

    print()
    print("| Backend | Device | Size MB | Infer ms (median / p95) | End-to-end ms | Cracked F1 "
          "| Same prediction as first |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['backend']} | {r['device']} | {r['size_mb']:.1f} | {r['infer_ms_median']:.2f} / "
              f"{r['infer_ms_p95']:.2f} | {r['e2e_ms_median']:.2f} | {r['cracked_f1']:.4f} | "
              f"{r['agreement_with_ref']:.2%} |")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"imgsz": args.imgsz, "split": args.split, "n_timed": args.n,
                                        "rows": rows}, indent=2))
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
