# Roadmap

## v0.1 — Dataset + Baseline
- [x] SDNET2018 download (Kaggle, via Colab) — 56,092 patches
- [x] train/val/test split (70/15/15, stratified) — `scripts/prepare_data.py`
- [x] YOLOv8n-cls fine-tune (Google Colab, T4, 30 epochs)
- [x] Target: **cracked-class F1 > 0.75** on test — achieved **0.814** (P 0.905 / R 0.740)
      (SDNET2018 has no boxes, so mAP@0.5 is not measurable; F1 replaces it)
- [x] First commit: data prep script + notebook
- [x] Tune decision threshold — `scripts/tune_threshold.py`; recall 0.90 costs ~9× false alarms (see README)
- [x] 256px input + cracked oversampling ×2 (notebook 02) — rejected: F1 0.803 vs 0.814, 1,055 vs 869 false alarms
      at 90% recall; it shifts the operating point but does not rank cracks better (see README)
- [ ] Inspect missed cracks for label noise (`scripts/show_errors.py` grids), then decide: document noise and move
      to v0.2, or try a bigger backbone (yolov8s-cls / yolo11n-cls)

## v0.2 — Model Optimization
- [ ] ONNX export
- [ ] TensorRT FP16 conversion
- [ ] Inference on Jetson TX2 (fallback: Colab GPU / laptop CPU benchmark)
- [ ] Latency table: PyTorch vs ONNX vs TRT

## v0.3 — Inference Pipeline
- [ ] CLI: `python detect.py --input image/video`
- [ ] Sliding window over large surfaces → crack heatmap / boxes
- [ ] Save annotated output

## v0.4 — Polish + Portfolio
- [ ] Modular code (`src/` layout)
- [ ] Unit tests (pytest)
- [ ] README: problem, dataset, results, demo GIF
- [ ] GitHub Actions: lint + test CI
- [ ] Model weights → Hugging Face Hub or GitHub release

**DONE:** publishable portfolio project with a ConTech narrative.
