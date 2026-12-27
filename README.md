# surface-anomaly-detector

[![CI](https://github.com/hasanbahcecii/surface-anomaly-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/hasanbahcecii/surface-anomaly-detector/actions/workflows/ci.yml)

Crack detection on concrete surfaces (bridge decks, pavements, walls) for construction-tech inspection workflows.
A 1.4M-parameter YOLOv8-nano classifier is trained on SDNET2018, exported to ONNX and TensorRT for edge
inference, and run as a sliding window over large surface photos to show where the cracks are.

![Demo: three photos, each followed by the model's crack heatmap](docs/demo.gif)

*`detect.py` with the per-photo model on open-licence photos (default threshold 0.5, scale 1): yellow to red is
P(cracked) per tile, boxes are connected flagged regions. On 5 hand-marked photos the flagged cells cover 79% of
the crack cells at 70% precision; distant shots and strong perspective do worse
([experiment 11](docs/EXPERIMENTS.md#11-hand-marked-crack-cells-and-a---scale-sweep-notebook-08)). Made with
`tools/make_demo_gif.py`.*

| | |
|---|---|
| **Cracked-class F1**, 32 test photos never seen in training (7,794 patches) | **0.835**, 95% CI 0.80–0.87 (precision 0.906, recall 0.775) |
| **Latency**, TensorRT FP16 on a T4 (batch 1) | **0.77 ms** per patch, 3× faster than PyTorch |
| **Latency**, ONNX Runtime on 2 CPU cores | 4.8 ms per patch |
| Training | 30 epochs, ~2 h on a free Colab T4 |

> **Status:** v0.1 (dataset + baseline), v0.2 (ONNX / TensorRT) and the v0.2.1 per-photo split are done. The
> first split shared every source photo between train and test; on a split by photo the score did not drop
> (0.835 vs 0.817). A bootstrap over photos gives a 95% interval of 0.80–0.87, so F1 differences below ~0.03
> cannot be told apart on one split. v0.3, the sliding-window CLI, is done: a 12 MP photo takes 1.1–1.3 s on a
> T4, and on 5 hand-marked photos the flagged cells cover 79% of the crack cells at 70% precision. v0.4 (packaging,
> CI, release) is done too: weights are on the
> [v0.4.0 release](https://github.com/hasanbahcecii/surface-anomaly-detector/releases/tag/v0.4.0). See [ROADMAP.md](ROADMAP.md).

## Why this is harder than it looks

- **No boxes.** SDNET2018 labels whole 256×256 patches as cracked or uncracked. So the model is a patch
  classifier and the target is cracked-class F1 instead of mAP. Tiling over large photos provides the localization (v0.3).
- **Imbalanced.** Only 15% of patches are cracked; a model that never says "cracked" is 85% accurate. Accuracy is
  reported, but cracked-class F1 is the headline.
- **Noisy labels.** Many of the model's most confident mistakes look like labelling errors (see below). This likely
  caps the score any model can reach on this data: a newer backbone (YOLO11n) did not beat the baseline.

## Quick start

All training and GPU work runs on Google Colab (free T4). To run a notebook:

1. Open it and set **Runtime → T4 GPU**.
2. Add your Kaggle key as the Colab secrets `KAGGLE_USERNAME` and `KAGGLE_KEY`.
3. Choose **Run all**.

| Notebook | Purpose |
|---|---|
| [`01_train_baseline_colab`](notebooks/01_train_baseline_colab.ipynb) | download, split, train, evaluate, tune threshold |
| [`02_improve_recall_colab`](notebooks/02_improve_recall_colab.ipynb) | 256px + oversampling experiment, error grids |
| [`03_export_benchmark_colab`](notebooks/03_export_benchmark_colab.ipynb) | ONNX / TensorRT export and latency benchmark |
| [`04_yolo11n_colab`](notebooks/04_yolo11n_colab.ipynb) | YOLO11n backbone comparison |
| [`05_grouped_split_colab`](notebooks/05_grouped_split_colab.ipynb) | baseline retrained on a per-photo split |
| [`06_bootstrap_colab`](notebooks/06_bootstrap_colab.ipynb) | 95% interval over photos for the per-photo F1 |
| [`07_detect_demo_colab`](notebooks/07_detect_demo_colab.ipynb) | `detect.py` on the demo photos with every backend, agreement + throughput |
| [`08_cells_scale_colab`](notebooks/08_cells_scale_colab.ipynb) | heatmaps vs hand-marked crack cells, `--scale` sweep |
| [`09_trt_fp32_colab`](notebooks/09_trt_fp32_colab.ipynb) | TensorRT FP16 vs FP32 engine: tile-score agreement with PyTorch, speed |

### Find cracks in a photo (v0.3)

Trained weights (`best.pt`, `best.onnx`, `threshold.json`) are on the
[v0.4.0 release](https://github.com/hasanbahcecii/surface-anomaly-detector/releases/tag/v0.4.0):

```bash
gh release download v0.4.0 -R hasanbahcecii/surface-anomaly-detector   # or download them from the release page
pip install -e ".[onnx]"                                         # the crackdet package + ONNX Runtime
crackdet-detect --input wall.jpg --weights best.onnx             # or best.pt / best.engine, or a folder / video
crackdet-detect --input wall.jpg --weights best.onnx --profile sensitive --threshold-json threshold.json
```

`python detect.py ...` does the same from a checkout without installing.

The photo is covered by 256 px tiles every 128 px; each tile is classified and the scores are averaged into a
heatmap. Output in `outputs/`: `<name>_overlay.jpg` (flagged area coloured yellow to red, boxes around regions)
and `<name>.json` (regions, flagged area, backend, timings; `--save-tiles` adds every tile's score). Videos:
every `--every`-th frame is analysed and an annotated MP4 is written. `--scale` resizes the photo first, because
the model only knows SDNET's patch scale (try 1.5–2 for distant shots of thin cracks, 0.5 for close-ups of
wide ones; [experiment 11](docs/EXPERIMENTS.md#11-hand-marked-crack-cells-and-a---scale-sweep-notebook-08)). Tiles are preprocessed in batches (`--preprocess fast`, default);
`--preprocess ultralytics` uses Ultralytics' per-tile path as a reference. TensorRT engines are FP16 by default;
`scripts/export.py --fp32-engine` builds one that reproduces PyTorch's scores to 0.0001 (experiment 12).

Development: `pip install -e ".[dev,onnx]"`, then `ruff check .` and `pytest` (CPU only, no dataset: synthetic
images and a tiny model). GitHub Actions runs both on every push.

Step-by-step instructions, Drive layout and troubleshooting: [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Dataset

[SDNET2018](https://digitalcommons.usu.edu/all_datasets/48/): 56,092 concrete patches of 256×256 px from bridge
decks, walls and pavements, labelled cracked / uncracked. The notebook downloads it from the Kaggle mirror.
SDNET2018 is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) by its authors:

> Maguire, M., Dorafshan, S., & Thomas, R. J. (2018). SDNET2018: A concrete crack image dataset for machine
> learning applications. Utah State University. https://doi.org/10.15142/T3TD19

The dataset is not redistributed here. Weights trained on it carry this attribution.

Split 70 / 15 / 15, stratified by surface × label, seed 42. `scripts/prepare_data.py` makes the split and writes
`split_manifest.csv`. Each split is 15.1% cracked.

## Results

### Baseline (yolov8n-cls, 224px, 30 epochs)

SDNET2018's patches come from 230 photos. The first split was random per patch, so every photo had patches in
train, val and test. The per-photo split (`prepare_data.py --group-by-source`, notebook 05) keeps each photo in
one split; it is the headline from now on.

| Model | Split | Val F1 | Cracked P | Cracked R | **Test F1** | Accuracy |
|---|---|---|---|---|---|---|
| Majority class ("never cracked") | – | – | – | 0.000 | 0.000 | 0.849 |
| yolov8n-cls | random per patch (Nov) | – | 0.905 | 0.740 | 0.814 | 0.949 |
| yolov8n-cls | random per patch (Dec re-score) | 0.810 | 0.901 | 0.747 | 0.817 | 0.949 |
| yolov8n-cls | **per photo** | **0.803** | 0.906 | 0.775 | **0.835** | 0.954 |

On the per-photo test split the model finds 909 of 1,173 cracked patches, misses 264 and raises 94 false alarms
on 6,621 uncracked patches. Two things stand out:

- **Leakage did not inflate the score measurably.** Val F1 moved 0.810 → 0.803, test F1 0.817 → 0.835. Patches
  of one photo seem to share less than expected, or the label noise dominates.
- **The test split is small in photos** (32; val has 36). Resampling whole photos 1,000× (`scripts/bootstrap_f1.py`,
  notebook 06) gives these 95% intervals:

  | Split | Threshold | Precision | Recall | F1 |
  |---|---|---|---|---|
  | test | argmax | 0.906 [0.876, 0.932] | 0.775 [0.723, 0.836] | **0.835 [0.804, 0.870]** |
  | val | argmax | 0.890 [0.861, 0.919] | 0.732 [0.688, 0.775] | 0.803 [0.773, 0.831] |
  | test | 0.07 (high sensitivity) | 0.453 [0.399, 0.513] | 0.930 [0.904, 0.955] | 0.609 [0.557, 0.663] |

  The intervals are about ±0.03 wide, so the val/test gap and the random-split score (0.817) are all within
  photo-sampling noise. Model comparisons therefore need a paired test on the same photos (ROADMAP).

### Choosing the decision threshold

Thresholds on P(cracked) are chosen on **val** and reported on **test** (`scripts/tune_threshold.py`). Per-photo
split:

| Operating point | Threshold | Val F1 | P | R | F1 | Missed cracks | False alarms |
|---|---|---|---|---|---|---|---|
| Argmax (default) | 0.500 | 0.803 | 0.906 | 0.775 | 0.835 | 264 | 94 |
| F1-optimal (on val) | 0.340 | 0.809 | 0.842 | 0.812 | 0.827 | 221 | 178 |
| High sensitivity (val recall ≥ 0.90) | 0.070 | 0.613 | 0.453 | 0.930 | 0.609 | 82 | 1,318 |

The val-optimal threshold is worse than argmax on test, and the threshold tuned for 90% val recall gives 93% test
recall: thresholds do not carry over exactly between unseen photos. Argmax stays the default; the
high-sensitivity point (14× the false alarms) will be an opt-in profile in the CLI.

### Trying to buy recall from the model (rejected)

We retrained at the native 256px with the cracked train patches doubled. This moved the operating point (+25
cracks found, +68 false alarms) but lowered F1 at every threshold: 0.803 vs 0.814, and 1,055 vs 869 false alarms
at 90% recall (random split). A YOLO11n backbone did not help either (val F1 0.806 vs 0.810). Details: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

### Label noise caps the score

The most confident test errors of the v2 model (experiment 3; the baseline's grids look alike) are mostly
labelling problems:

- **Missed cracks** (labelled cracked, P(cracked) < 0.03): most show no visible crack, only texture, pores or
  spalling.
- **False alarms** (labelled uncracked, P(cracked) > 0.92): many show an obvious crack.

| Missed cracks (lowest P) | False alarms (highest P) |
|---|---|
| ![missed](docs/v2_missed_cracks.png) | ![false alarms](docs/v2_false_alarms.png) |

This suggests F1 in the low 0.80s is near what this data can measure. That is a hypothesis until a relabelled sample
puts a number on the noise, but it is enough to stop model tuning for now.

### Inference speed

Models are exported with `scripts/export.py` and timed with `scripts/benchmark.py` (notebook 03). Batch 1, imgsz
224, median over 500 test patches (200 on CPU). *Model* is the network call alone; *end to end* also includes
image loading and preprocessing. Accuracy is re-measured on the full test split for each backend. These are the
random-split weights; latency does not depend on the split, and v0.3 re-exports the per-photo model.

| Backend | Device | Precision | Size | Model ms (p95) | End-to-end ms | Cracked F1 | Same answer as PyTorch |
|---|---|---|---|---|---|---|---|
| PyTorch | Tesla T4 | FP32 | 3.0 MB | 2.31 (2.97) | 5.50 | 0.8172 | – |
| ONNX Runtime (CUDA) | Tesla T4 | FP32 | 5.8 MB | 1.95 (2.01) | 4.42 | 0.8172 | 100% |
| **TensorRT** | Tesla T4 | **FP16** | 7.6 MB | **0.77** (0.81) | **3.23** | 0.8167 | 99.99% (1 of 8,413) |
| PyTorch | Xeon 2.0 GHz, 2 vCPU | FP32 | 3.0 MB | 9.02 (14.30) | 11.43 | 0.8172 | – |
| ONNX Runtime | Xeon 2.0 GHz, 2 vCPU | FP32 | 5.8 MB | 4.80 (5.71) | 7.96 | 0.8172 | 100% |

- TensorRT FP16 runs the model 3× faster than PyTorch with no measurable accuracy cost. On CPU, ONNX Runtime is
  ~1.9× faster than PyTorch.
- With TensorRT, image loading and preprocessing take ~2.5 of the 3.2 ms. The v0.3 pipeline batches tiles and
  their preprocessing; on a 12 MP photo TensorRT FP16 then runs ~1,150 tiles/s (experiments 10 and 12).
- Here the baseline scores F1 0.8172; in the November run it scored 0.8139, with the same weights and split.
  A second session on the same day gave 0.8172 again, so the shift comes from the Colab environment (likely
  image libraries, not logged in November). Later runs log `pip freeze`
  ([experiment 5b](docs/EXPERIMENTS.md#5b-the-baseline-score-depends-on-the-session)).

## Limitations

- **Few test photos.** The per-photo test split has 32 photos, so its F1 has a 95% interval of about ±0.03
  (0.804–0.870). The random split's leakage is fixed
  ([experiments 6–7](docs/EXPERIMENTS.md#6-source-photo-leakage-check-scriptscheck_splitpy)).
- **No per-surface results yet.** The per-photo split tags decks, pavements and walls correctly; F1 per surface
  is on the roadmap.
- **Scale.** The model only knows SDNET's camera distance. On 5 hand-marked photos (experiment 11) the default
  scale finds 79% of crack cells with 70% precision, but a distant shot of thin cracks needs `--scale 1.5`–`2`,
  a close-up of wide cracks `--scale 0.5`, and a photo with strong perspective has no good single scale.
- **Crack-free photos are not tested.** All demo photos contain cracks, so false alarms on clean concrete are
  measured only on SDNET's test patches.
- **Latency is from a T4**, not a Jetson. The numbers show relative gains, not absolute edge latency.

## Repo layout

```
pyproject.toml             the crackdet package (pip install -e .), ruff and pytest settings
detect.py                  thin wrapper around crackdet.cli (installed as crackdet-detect)
src/crackdet/cli.py        CLI: image / folder / video -> heatmap overlay + JSON report
src/crackdet/detector.py   Detector: tiles -> any Ultralytics backend (.pt / .onnx / .engine) -> heatmap
src/crackdet/tiling.py     tile grid, padding, stitching
src/crackdet/regions.py    connected regions + overlay drawing
src/crackdet/data.py       SDNET2018 file discovery, random and per-photo splits
src/crackdet/metrics.py    threshold sweep / choice, bootstrap over photos
src/crackdet/cells.py      cell-level scores against hand-marked cracks
tests/                     pytest (CPU, synthetic): tiling, regions, splits, metrics, cells, ONNX parity
.github/workflows/ci.yml   ruff + pytest on every push
tools/label_cells.html     mark crack cells on a photo in the browser -> assets/labels/<photo>.cells.json
tools/make_demo_gif.py     README GIF from detect.py overlays
scripts/prepare_data.py    SDNET2018 -> train/val/test folders (+ split_manifest.csv)
scripts/check_split.py     surface tags + source-photo overlap between splits (CPU)
scripts/bootstrap_f1.py    95% interval for P / R / F1, resampling whole photos (CPU)
scripts/evaluate.py        per-class precision / recall / F1 on a split (optional --threshold)
scripts/tune_threshold.py  pick the cracked-class threshold on val, report on test
scripts/show_errors.py     image grids of the most confident missed cracks / false alarms
scripts/export.py          checkpoint -> ONNX (FP32) / TensorRT engine (FP16)
scripts/benchmark.py       latency + accuracy per backend (PyTorch, ONNX Runtime, TensorRT)
scripts/eval_cells.py      heatmap vs hand-marked crack cells, per --scale (P / R / F1, AP)
notebooks/                 Colab notebooks 01-09
docs/                      experiment log, decisions, reproduction guide, error grids
data/                      (gitignored) raw + processed data
```

## License

Code: [MIT License](LICENSE), copyright 2026 hasanbahcecii. Data: SDNET2018 is CC BY 4.0 by its authors
(see [Dataset](#dataset)); trained weights carry that attribution. Demo photos: their own licences, listed in
[assets/ATTRIBUTION.md](assets/ATTRIBUTION.md).

## Documentation

- [ROADMAP.md](ROADMAP.md): phases, acceptance criteria, what's next
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): every run with its settings and numbers
- [docs/DECISIONS.md](docs/DECISIONS.md): why the project is built the way it is
- [docs/REPRODUCE.md](docs/REPRODUCE.md): running the notebooks, Drive layout, troubleshooting
