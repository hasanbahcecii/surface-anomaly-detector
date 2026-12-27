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
- [x] Inspect errors for label noise: most confident misses show no crack and many confident false alarms show
      one (README "Label noise caps the score"). Model work stops; baseline goes to v0.2
- [ ] yolo11n-cls side run (notebook 04, same recipe; also re-scores the baseline in one session). Optional later: fix surface inference for the patches tagged `unknown`

## v0.2 — Model Optimization
- [x] ONNX export — `scripts/export.py`, notebook 03
- [x] TensorRT FP16 conversion — 3× faster than PyTorch on a T4, 1 of 8,413 test predictions changes
- [x] Inference benchmark — no Jetson TX2 available: Colab T4 GPU + Colab CPU (`scripts/benchmark.py`)
- [x] Latency table: PyTorch vs ONNX vs TRT, with accuracy parity on the test split (README)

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
