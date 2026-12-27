"""Export a trained YOLOv8-cls checkpoint to ONNX and/or TensorRT.

Files are written next to the checkpoint (best.pt -> best.onnx, best.engine).
A TensorRT engine is tied to the GPU and TensorRT version it was built on,
so build it on the machine that will run it (here: the Colab T4).

Usage:
    python scripts/export.py --weights runs/baseline/weights/best.pt --formats onnx engine
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--formats", nargs="+", default=["onnx", "engine"], choices=["onnx", "engine"])
    ap.add_argument("--imgsz", type=int, default=224, help="must match the training size")
    ap.add_argument("--fp32-engine", action="store_true", help="build the TensorRT engine in FP32 instead of FP16")
    ap.add_argument("--device", default="0", help="GPU index; TensorRT needs a GPU")
    ap.add_argument("--dynamic", action="store_true",
                    help="dynamic batch size, so detect.py can send many tiles per call (default: batch 1)")
    ap.add_argument("--batch", type=int, default=1, help="TensorRT with --dynamic: largest batch the engine accepts")
    args = ap.parse_args()

    from ultralytics import YOLO

    for fmt in args.formats:
        model = YOLO(str(args.weights))  # fresh model per export; export mutates it
        if fmt == "onnx":
            # Static batch 1, FP32: the portable reference for CPU and GPU runtimes.
            out = model.export(format="onnx", imgsz=args.imgsz, simplify=True, device=args.device,
                               dynamic=args.dynamic)
        else:
            # quantize=16: FP16 (TensorRT 11 casts the ONNX graph with ModelOpt AutoCast); None: plain FP32.
            out = model.export(format="engine", imgsz=args.imgsz, quantize=None if args.fp32_engine else 16,
                               device=args.device, dynamic=args.dynamic, batch=args.batch)
        size_mb = Path(out).stat().st_size / 1e6
        print(f"{fmt}: {out} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
