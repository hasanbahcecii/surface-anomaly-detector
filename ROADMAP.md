# Roadmap

Goal: a construction-tech portfolio project ready to publish. A small crack classifier is trained on SDNET2018,
optimized for edge inference, and run as a sliding window over large surface photos to show where the cracks are.

Rules for every phase:
- Training and GPU work run on Google Colab (no local GPU).
- Every number in the README comes from a script in this repo.
- Experiments are logged in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) and decisions in
  [docs/DECISIONS.md](docs/DECISIONS.md).

## v0.1 — Dataset + Baseline ✅
- [x] SDNET2018 download (Kaggle, via Colab): 56,092 patches
- [x] train/val/test split (70/15/15, stratified by surface × label, seed 42): `scripts/prepare_data.py`
- [x] YOLOv8n-cls fine-tune (Colab T4, 30 epochs, ~2.1 h)
- [x] Target **cracked-class F1 > 0.75** on test: achieved **0.814** (P 0.905 / R 0.740).
      SDNET2018 has no boxes, so mAP@0.5 (the original target) can't be measured; cracked-class F1 replaces it
- [x] Decision threshold tuned on val (`scripts/tune_threshold.py`): 90% recall costs ~9× false alarms
- [x] 256px input + cracked oversampling ×2 (notebook 02): rejected, F1 0.803 vs 0.814
- [x] Error review: most confident mistakes are label noise, so model tuning stops here

## v0.2 — Model Optimization ✅
- [x] ONNX export (`scripts/export.py`, notebook 03)
- [x] TensorRT FP16: 3× faster than PyTorch on a T4; 1 of 8,413 test predictions changes
- [x] Benchmark on Colab T4 + Colab CPU (`scripts/benchmark.py`). No Jetson TX2 was available, so we used the
      planned fallback
- [x] Latency table PyTorch vs ONNX vs TensorRT, with accuracy checked on the full test split (README)

## v0.2.1 — Evaluation integrity (in progress, before v0.3)

Patch names are `<source photo>-<patch>` (e.g. `7050-1`, `7050-3`), and the split was random per patch. The
check confirmed it: all 230 source photos have patches in train, val and test, so the test F1 is optimistic. The
13,620 deck patches, which the Kaggle mirror keeps in top-level `Cracked/` and `Non-cracked/` folders, were tagged
`unknown` (experiment 6).

Order matters: renaming a surface group changes the seeded split, so fix the surface tags first and re-split once.

- [x] **Check** `split_manifest.csv` with `scripts/check_split.py` (CPU): all 230 photo keys are in more than one
      split; `unknown` = the deck folders
- [x] **Fix surface tags** in `prepare_data.py` so no patch is `unknown` (grouped mode only, so the old random
      split still reproduces exactly)
- [x] **Group split**: `--group-by-source` puts all patches of a (surface, photo ID) in one split, per surface, with
      the crack ratio balanced (225 of 230 photos have both labels); the script asserts that no key is shared
- [x] **Keep old results**: new data dir `data/processed_grouped`, new run `baseline_grouped`;
      `runs/baseline` stays untouched. The retrain notebook sets AdamW explicitly and asserts Ultralytics 8.4.210
- [x] **Log the environment**: notebook 05 saves `pip freeze`, the manifest and the leakage report next to the run
- [x] Retrain the baseline overnight on Colab (notebook 05): evaluate, tune the threshold, error grids. Latency
      does not depend on the split, so the v0.2 table stands; re-export ONNX from the new weights for v0.3
- [x] README reports both splits; the per-photo split becomes the headline (test F1 0.835, val 0.803)
- [x] **Bootstrap interval over photos** (notebook 06): test F1 0.835 [0.804, 0.870], val 0.803 [0.773, 0.831]
- [ ] **Paired comparison** (D13): `bootstrap_f1.py --compare other_scores.csv` bootstraps the F1 difference of
      two models on the same photos; used for any future model change
- [ ] Check whether the random split differs between sessions (experiment 5b, cause b): re-run it and compare with
      the November `split_manifest.csv`; fix the `mv` in notebooks 01–04 only after that, since it changes their split
- [x] yolo11n-cls side run (notebook 04). **Adoption rule**, decided on val, not test: val F1 at least
      0.01 above the baseline's, and batch-1 latency from `benchmark.py` within 20% on T4 and CPU. Result: val F1
      0.806 vs 0.810, rejected; the baseline stays (experiment 5, D10)

Done when: no (surface, photo ID) key is in two splits (asserted by the script), no patch is `unknown`, and the
README headline F1 comes from that split.

## v0.3 — Inference Pipeline ✅

`python detect.py --input <image | folder | video> --weights best.{pt,onnx,engine}`

- [x] **Tiling**: cut the input into 256×256 tiles (the SDNET patch size) with stride 128 and pad the borders.
      Flags: `--tile`, `--stride`, and `--scale`, which resizes the image first so its scale matches SDNET's
      camera distance (the only scale the model knows)
- [x] **Batched inference**: run each image's tiles in batches. This means re-exporting ONNX/TensorRT with a
      dynamic or fixed batch size (today's exports are batch 1), and it also attacks the preprocessing bottleneck
      found in v0.2. *Done:* `detect.py` sends tiles in batches of `--batch`; Ultralytics feeds batch-1 exports
      one tile at a time; `export.py --dynamic [--batch N]` exports a dynamic batch; the detector warms up once
      so per-image timings are steady-state. *Left:* re-export the per-photo model on Colab and measure
- [x] **Any backend**: `.pt`, `.onnx`, `.engine` through the same Ultralytics loader
- [x] **Outputs**: a heatmap overlay (P(cracked) per tile, averaged where tiles overlap), boxes around connected
      flagged regions, and a JSON report (tile scores, flagged area %, backend, timings)
- [x] **Threshold profiles**: `--threshold` defaults to 0.5 (argmax). `--profile sensitive` uses the high-recall
      threshold tuned on val, read from `threshold.json`
- [x] **Video**: every Nth frame (`--every`), annotated MP4 out
- [x] **Demo images**: 5 open-licence photos from Wikimedia Commons in `assets/photos/` (two bridge piers, a
      wall, a pavement, a CC0 texture), sources in `assets/ATTRIBUTION.md`. None is crack-free yet, so false
      alarms on clean concrete are not measured
- [x] Throughput table: tiles/s and seconds per 12 MP photo, per backend (Colab T4 and CPU), experiment 9.
      12 MP photo: 1.8 s PyTorch on T4, 6.4 s ONNX Runtime on 2 vCPUs. GPU backends are preprocessing-bound
- [x] **Batched preprocessing** (`--preprocess fast`, default; experiment 10): 12 MP photo 1.9 → 1.3 s on a T4
      (TensorRT network step 0.67 s), 5.8 s with ONNX Runtime on 2 CPU cores; tile scores within 0.008 of
      Ultralytics' own path, no flagged-tile change
- [x] **Hand-marked cracks + scale sweep** (experiment 11): `tools/label_cells.html`, `assets/labels/` (299
      cracked cells on 5 photos), `scripts/eval_cells.py`, notebook 08. Scale 1: cell P 0.70, R 0.79, F1 0.74,
      AP 0.82; no other scale wins on every photo, so the default stays 1 (D14)

Done when:
- one command turns a phone photo of a cracked wall into an overlay image and a JSON report, on CPU with ONNX and
  on GPU with TensorRT;
- unit tests show tile coordinates and stitching are exact (a synthetic image with a known crack position gets
  its high scores in the right tiles);
- ONNX and TensorRT tile scores match PyTorch within 0.01 on the demo photos ✅ ONNX 0.0000 and TensorRT FP32
  0.0001 on the same preprocessing (experiment 12); TensorRT FP16, the default (D15), differs by up to 0.03 and
  flips about 1 decision in 1,000;
- on 3–5 hand-marked photos, the flagged tiles cover the marked cracks (reported as tile-level recall and
  precision, with the photos in `assets/`) ✅ 5 photos, 128 px cells: recall 0.79, precision 0.70 at scale 1;
  weak on the far bridge (R 0.34) and the perspective pavement (R 0.18), experiment 11.

## v0.4 — Polish + Portfolio ✅
- [x] `src/crackdet/` package (data, metrics, tiling, regions, detector, cells, cli) with `pyproject.toml`
      (`pip install -e .`, `crackdet-detect`); `scripts/` and `detect.py` import from it and still run from a
      plain checkout. prepare_data.py's manifests are byte-identical before and after (synthetic tree, both modes)
- [x] pytest on CPU with synthetic images, no dataset needed: split logic, threshold selection, tiling and
      stitching, metrics, bootstrap, ONNX ↔ PyTorch parity on a tiny model (41 tests, ~3 s)
- [x] Lint with ruff; GitHub Actions runs lint + tests on CPU for every push
- [x] README: demo GIF at the top (`docs/demo.gif`, `tools/make_demo_gif.py`), results, limitations, how to reproduce
- [x] Weights as a GitHub Release: [v0.4.0](https://github.com/hasanbahcecii/surface-anomaly-detector/releases/tag/v0.4.0)
      with `best.pt`, `best.onnx` and `threshold.json` (SHA-256 in `docs/release-v0.4.0.md`); checked to reproduce
      notebook 07 on CPU and re-downloaded to match the checksums. No TensorRT engine (tied to one GPU); no
      Hugging Face card yet
- [x] LICENSE for the code (owner's choice: MIT) and a note on SDNET2018's terms for the data and weights
      (CC BY 4.0, USU DigitalCommons record, DOI 10.15142/T3TD19; note and citation in the README)

**DONE:** a stranger can open the repo, see the demo, read honest numbers, and reproduce them on free Colab.

## Later / optional
- Report F1 per surface (deck / pavement / wall), once v0.2.1 has fixed the surface tags
- Relabel a sample of the confident errors to measure the label-noise rate
- Pixel-level crack segmentation (needs a dataset with masks, e.g. CrackForest / DeepCrack)
- Benchmark on a real edge device (Jetson Orin Nano)
