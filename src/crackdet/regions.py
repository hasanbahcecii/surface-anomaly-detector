"""Turn a crack heatmap into boxes and an overlay image (OpenCV)."""

from __future__ import annotations

import cv2
import numpy as np


def find_regions(heatmap: np.ndarray, threshold: float, min_area: int = 1) -> list[dict]:
    """Connected areas where heatmap >= threshold, largest first.

    Each region: x, y, w, h (pixels, original frame), area (flagged pixels), max and mean score inside it.
    """
    mask = (heatmap >= threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions = []
    for i in range(1, n):  # 0 is the background
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < min_area:
            continue
        values = heatmap[labels == i]
        regions.append({"x": x, "y": y, "w": w, "h": h, "area": area,
                        "max_score": round(float(values.max()), 4), "mean_score": round(float(values.mean()), 4)})
    return sorted(regions, key=lambda r: r["area"], reverse=True)


def overlay(image_bgr: np.ndarray, heatmap: np.ndarray, threshold: float, regions: list[dict],
            alpha: float = 0.5) -> np.ndarray:
    """Colour the heatmap over the image (only where score >= threshold, stronger for higher scores) and box
    each region."""
    # threshold..1 maps to the yellow..red half of JET, so every flagged pixel reads as a warning colour
    v = np.clip((heatmap - threshold) / max(1 - threshold, 1e-6), 0, 1)
    colour = cv2.applyColorMap((170 + 85 * v).astype(np.uint8), cv2.COLORMAP_JET)
    weight = np.where(heatmap >= threshold, alpha * (0.5 + 0.5 * v), 0.0)[..., None]
    out = (image_bgr * (1 - weight) + colour * weight).astype(np.uint8)
    line = max(2, round(min(image_bgr.shape[:2]) / 400))
    for r in regions:
        cv2.rectangle(out, (r["x"], r["y"]), (r["x"] + r["w"] - 1, r["y"] + r["h"] - 1), (0, 0, 255), line)
        cv2.putText(out, f"{r['max_score']:.2f}", (r["x"] + 3, r["y"] + 12 * line), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 * line, (0, 0, 255), line)
    return out
