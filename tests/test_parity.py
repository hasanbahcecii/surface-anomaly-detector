"""ONNX export of a tiny, untrained YOLOv8-cls model gives the same tile scores as PyTorch through Detector.

A few seconds on CPU (builds and exports a tiny model); skipped when ultralytics / onnxruntime are missing."""
import numpy as np
import pytest

pytest.importorskip("ultralytics")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")


def _crack_tile(rng, cracked: bool):
    import cv2

    tile = rng.normal(140, 15, (64, 64, 3)).clip(0, 255).astype(np.uint8)
    if cracked:
        x = int(rng.integers(10, 54))
        pts = np.stack([x + np.cumsum(rng.integers(-3, 4, 12)), np.linspace(0, 63, 12)], 1).astype(np.int32)
        cv2.polylines(tile, [pts], False, (40, 40, 40), int(rng.integers(2, 4)))
    return tile


@pytest.fixture(scope="module")
def tiny_weights(tmp_path_factory):
    """An untrained YOLOv8n-cls (2 classes) whose BatchNorm statistics are calibrated on synthetic tiles, and its
    ONNX export. With Ultralytics' fresh BatchNorm stats every input gives the same score, which would make the
    comparison meaningless; calibrated stats make scores depend on the tile. No training needed."""
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import ClassificationModel

    d = tmp_path_factory.mktemp("tiny")
    torch.manual_seed(0)
    net = ClassificationModel("yolov8n-cls.yaml", nc=2, verbose=False)
    rng = np.random.default_rng(0)
    tiles = np.stack([_crack_tile(rng, i % 2 == 0) for i in range(64)])[..., ::-1] / 255.0
    x = torch.from_numpy(np.ascontiguousarray(tiles)).permute(0, 3, 1, 2).float()
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None  # cumulative average over the calibration batches
    net.train()
    with torch.no_grad():
        for i in range(0, 64, 16):
            net(x[i:i + 16])
    net.eval()
    net.names = {0: "cracked", 1: "uncracked"}
    net.args = {"task": "classify", "imgsz": 64}
    pt = d / "tiny.pt"
    torch.save({"model": net, "train_args": {"task": "classify", "imgsz": 64}}, pt)
    onnx = YOLO(str(pt)).export(format="onnx", imgsz=64, dynamic=True, simplify=False, verbose=False)
    return pt, onnx


def test_onnx_matches_pytorch(tiny_weights):
    from crackdet.detector import Detector

    pt, onnx = tiny_weights
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:300, :420]
    img = (127 + 100 * np.sin(xx / 15) * np.cos(yy / 23))[..., None] + rng.normal(0, 20, (300, 420, 3))
    img[:, :140] *= 0.4  # tiles differ in brightness and texture
    img = img.clip(0, 255).astype(np.uint8)
    a = Detector(pt, imgsz=64, device="cpu", batch=8).detect(img)["scores"]
    b = Detector(onnx, imgsz=64, device="cpu", batch=8).detect(img)["scores"]
    assert a.shape == b.shape and len(a) > 1
    assert a.std() > 1e-3, "scores do not vary across tiles; the test would prove nothing"
    assert np.max(np.abs(a - b)) < 1e-4
