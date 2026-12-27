"""Sliding-window crack detector: tiles -> patch classifier -> heatmap -> regions.

Any Ultralytics classification checkpoint or export works (`.pt`, `.onnx`, `.engine`).

Two preprocessing paths, chosen with `preprocess=`:
- `ultralytics`: tiles go through `YOLO.predict`, exactly as in training and scripts/evaluate.py. Ultralytics
  prepares each tile on the CPU (numpy -> PIL -> bilinear resize -> tensor), about 1.4 ms per tile on a Colab
  CPU, which capped every GPU backend near 700 tiles/s (experiment 9).
- `fast` (default): the same steps for a whole batch at once: BGR->RGB, a batched uint8 bilinear resize with
  antialiasing (torchvision; matches PIL's BILINEAR to 1-2 grey levels), then /255 on the model's device, and
  the Ultralytics backend (AutoBackend) is called directly. Scores differ from `ultralytics` only by the
  resize kernels' rounding; tests/test_preprocess.py and `detect.py --preprocess ultralytics` check this.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .regions import find_regions
from .tiling import make_grid, stitch, tiles

POSITIVE = "cracked"
BACKENDS = {".pt": "PyTorch", ".onnx": "ONNX Runtime", ".engine": "TensorRT"}


def profile_threshold(weights: str | Path, profile: str, threshold_json: str | Path | None = None) -> float:
    """`default` -> 0.5 (argmax). `sensitive` -> the val-tuned threshold in threshold.json (tune_threshold.py),
    looked up next to the run (runs/<name>/threshold.json for runs/<name>/weights/best.pt) unless given."""
    if profile == "default":
        return 0.5
    if profile != "sensitive":
        raise ValueError(f"unknown profile {profile!r}")
    path = Path(threshold_json) if threshold_json else Path(weights).resolve().parent.parent / "threshold.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; pass --threshold-json or --threshold")
    return float(json.loads(path.read_text())["threshold"])


class Detector:
    def __init__(self, weights: str | Path, imgsz: int = 224, device: str | None = None, batch: int = 64,
                 tile: int = 256, stride: int = 128, scale: float = 1.0, threshold: float = 0.5,
                 min_area: int = 0, preprocess: str = "fast"):
        from ultralytics import YOLO  # imported here so tiling/regions stay usable without it

        self.weights = Path(weights)
        self.model = YOLO(str(weights), task="classify")
        self.imgsz, self.device, self.batch = imgsz, device, batch
        self.tile, self.stride, self.scale, self.threshold = tile, stride, scale, threshold
        self.min_area = min_area
        if preprocess not in ("fast", "ultralytics"):
            raise ValueError(f"preprocess must be 'fast' or 'ultralytics', got {preprocess!r}")
        self.preprocess = preprocess
        self.backend = BACKENDS.get(self.weights.suffix, self.weights.suffix)
        self._pos = None  # class index of `cracked`, known after the first predict for exported models
        # Warm up (session creation, CUDA/TensorRT init) so per-image timings measure steady-state work. The first
        # predict also builds the AutoBackend that the fast path calls, and tells us the class index of `cracked`.
        t = time.perf_counter()
        self._predict_scores(np.zeros((1, tile, tile, 3), np.uint8))
        if self.preprocess == "fast":
            self._fast_scores(np.zeros((min(batch, 8), tile, tile, 3), np.uint8))
        self.warmup_ms = round(1e3 * (time.perf_counter() - t), 1)

    def tile_scores(self, tile_images: np.ndarray) -> np.ndarray:
        """P(cracked) for each BGR tile."""
        if self.preprocess == "fast":
            return self._fast_scores(tile_images)
        return self._predict_scores(tile_images)

    def _fast_scores(self, tile_images: np.ndarray) -> np.ndarray:
        import torch
        import torchvision.transforms.v2.functional as TF
        from torchvision.transforms import InterpolationMode

        backend = self.model.predictor.model  # AutoBackend, built by the warm-up predict
        out = []
        with torch.inference_mode():
            for i in range(0, len(tile_images), self.batch):
                rgb = np.ascontiguousarray(tile_images[i:i + self.batch, ..., ::-1])  # BGR -> RGB
                x = torch.from_numpy(rgb).permute(0, 3, 1, 2)  # NCHW uint8
                if x.shape[-2:] != (self.imgsz, self.imgsz):
                    # uint8 bilinear + antialias on the CPU reproduces PIL's BILINEAR (what Ultralytics uses)
                    # to within 1-2 grey levels; a float resize on the GPU differs more.
                    x = TF.resize(x, [self.imgsz, self.imgsz], interpolation=InterpolationMode.BILINEAR,
                                  antialias=True)
                x = x.to(backend.device, non_blocking=True).float().div_(255).contiguous()
                y = backend(x)
                y = y[0] if isinstance(y, (list, tuple)) else y
                out.append(y[:, self._pos].float().cpu().numpy())
        return np.concatenate(out)

    def _predict_scores(self, tile_images: np.ndarray) -> np.ndarray:
        out = []
        for i in range(0, len(tile_images), self.batch):
            results = self.model.predict(list(tile_images[i:i + self.batch]), imgsz=self.imgsz,
                                         device=self.device, verbose=False)
            if self._pos is None:
                names = results[0].names
                self._pos = next(k for k, v in names.items() if v == POSITIVE)
            out += [float(r.probs.data[self._pos]) for r in results]
        return np.array(out)

    def detect(self, image_bgr: np.ndarray) -> dict:
        """Run on one BGR image. Returns heatmap (original size), regions, per-tile scores and a JSON-ready
        report."""
        t0 = time.perf_counter()
        h0, w0 = image_bgr.shape[:2]
        work = image_bgr
        if self.scale != 1.0:
            size = (max(1, round(w0 * self.scale)), max(1, round(h0 * self.scale)))
            work = cv2.resize(image_bgr, size, interpolation=cv2.INTER_AREA if self.scale < 1 else cv2.INTER_LINEAR)
        grid = make_grid(*work.shape[:2], self.tile, self.stride)
        tile_images = tiles(work, grid)
        t1 = time.perf_counter()
        scores = self.tile_scores(tile_images)
        t2 = time.perf_counter()
        heat = stitch(scores, grid)
        if self.scale != 1.0:
            heat = cv2.resize(heat, (w0, h0), interpolation=cv2.INTER_LINEAR)
        regions = find_regions(heat, self.threshold, self.min_area)
        t3 = time.perf_counter()

        inv = 1 / self.scale
        report = {
            "image_size": [w0, h0],
            "weights": str(self.weights), "backend": self.backend, "preprocess": self.preprocess,
            "tile": self.tile, "stride": self.stride, "scale": self.scale, "threshold": self.threshold,
            "n_tiles": grid.n_tiles,
            "flagged_tiles": int((scores >= self.threshold).sum()),
            "flagged_area_pct": round(100 * float((heat >= self.threshold).mean()), 3),
            "max_score": round(float(scores.max()), 4),
            "regions": regions,
            "timings_ms": {"tiling": round(1e3 * (t1 - t0), 1), "inference": round(1e3 * (t2 - t1), 1),
                           "post": round(1e3 * (t3 - t2), 1), "total": round(1e3 * (t3 - t0), 1)},
            # tile boxes in original-image pixels
            "tiles": [{"x": round(x0 * inv), "y": round(y0 * inv), "w": round((x1 - x0) * inv),
                       "h": round((y1 - y0) * inv), "score": round(float(s), 4)}
                      for (x0, y0, x1, y1), s in zip(grid.boxes(), scores)],
        }
        return {"heatmap": heat, "regions": regions, "scores": scores, "grid": grid, "report": report}
