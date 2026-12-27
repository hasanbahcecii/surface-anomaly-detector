# surface-anomaly-detector

Crack detection on concrete surfaces (bridge decks, pavements, walls) for construction-tech inspection workflows.
A 1.4M-parameter YOLOv8-nano classifier is trained on SDNET2018, exported to ONNX and TensorRT for edge
inference, and (next) run as a sliding window over large surface photos to show where the cracks are.

| | |
|---|---|
| **Cracked-class F1** (held-out test, 8,413 patches) | **0.814** (precision 0.905, recall 0.740) |
| **Latency**, TensorRT FP16 on a T4 (batch 1) | **0.77 ms** per patch, 3× faster than PyTorch |
| **Latency**, ONNX Runtime on 2 CPU cores | 4.8 ms per patch |
| Training | 30 epochs, ~2 h on a free Colab T4 |

> **Status:** v0.1 (dataset + baseline) and v0.2 (ONNX / TensorRT) are done. **The F1 above is optimistic:**
> the random split puts patches of every source photo in train and test (v0.2.1 check). A per-photo retrain
> (notebook 05) will replace the headline. Then v0.3, the sliding-window CLI. See [ROADMAP.md](ROADMAP.md).

## Why this is harder than it looks

- **No boxes.** SDNET2018 labels whole 256×256 patches as cracked or uncracked. So the model is a patch
  classifier and the target is cracked-class F1 instead of mAP. Tiling will provide localization (v0.3).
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

Step-by-step instructions, Drive layout and troubleshooting: [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Dataset

[SDNET2018](https://digitalcommons.usu.edu/all_datasets/48/): 56,092 concrete patches of 256×256 px from bridge
decks, walls and pavements, labelled cracked / uncracked. The notebook downloads it from the Kaggle mirror.

Split 70 / 15 / 15, stratified by surface × label, seed 42. `scripts/prepare_data.py` makes the split and writes
`split_manifest.csv`. Each split is 15.1% cracked.

## Results

### Baseline (yolov8n-cls, 224px, 30 epochs)

| Model | Params | Cracked P | Cracked R | **Cracked F1** | Accuracy |
|---|---|---|---|---|---|
| Majority class ("never cracked") | – | – | 0.000 | 0.000 | 0.849 |
| yolov8n-cls | 1.44M | 0.905 | 0.740 | **0.814** | 0.949 |

The model finds 940 of the 1,271 cracked test patches and misses 331. It raises false alarms on 99 of the 7,142
uncracked patches.

### Choosing the decision threshold

Thresholds on P(cracked) are chosen on **val** and reported on **test** (`scripts/tune_threshold.py`).

| Operating point | Threshold | P | R | F1 | Missed cracks | False alarms |
|---|---|---|---|---|---|---|
| Argmax (default) | 0.500 | 0.905 | 0.740 | 0.814 | 331 | 99 |
| F1-optimal | 0.465 | 0.894 | 0.748 | 0.815 | 320 | 113 |
| High sensitivity (val recall ≥ 0.90) | 0.095 | 0.568 | 0.898 | 0.696 | 130 | 869 |

Reaching 90% recall cuts missed cracks from 331 to 130 but raises false alarms ~9×. Argmax stays the default.
The high-sensitivity point will be an opt-in profile in the CLI.

### Trying to buy recall from the model (rejected)

We retrained at the native 256px with the cracked train patches doubled. This moved the operating point (+25
cracks found, +68 false alarms) but lowered F1 at every threshold: 0.803 vs 0.814, and 1,055 vs 869 false alarms
at 90% recall. Details: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

### Label noise caps the score

The most confident test errors of the v2 model (experiment 3; the baseline's grids look alike) are mostly
labelling problems:

- **Missed cracks** (labelled cracked, P(cracked) < 0.03): most show no visible crack, only texture, pores or
  spalling.
- **False alarms** (labelled uncracked, P(cracked) > 0.92): many show an obvious crack.

| Missed cracks (lowest P) | False alarms (highest P) |
|---|---|
| ![missed](docs/v2_missed_cracks.png) | ![false alarms](docs/v2_false_alarms.png) |

This suggests F1 around 0.81 is near what this data can measure. That is a hypothesis until a relabelled sample
puts a number on the noise, but it is enough to stop model tuning for now.

### Inference speed

Models are exported with `scripts/export.py` and timed with `scripts/benchmark.py` (notebook 03). Batch 1, imgsz
224, median over 500 test patches (200 on CPU). *Model* is the network call alone; *end to end* also includes
image loading and preprocessing. Accuracy is re-measured on the full test split for each backend.

| Backend | Device | Precision | Size | Model ms (p95) | End-to-end ms | Cracked F1 | Same answer as PyTorch |
|---|---|---|---|---|---|---|---|
| PyTorch | Tesla T4 | FP32 | 3.0 MB | 2.31 (2.97) | 5.50 | 0.8172 | – |
| ONNX Runtime (CUDA) | Tesla T4 | FP32 | 5.8 MB | 1.95 (2.01) | 4.42 | 0.8172 | 100% |
| **TensorRT** | Tesla T4 | **FP16** | 7.6 MB | **0.77** (0.81) | **3.23** | 0.8167 | 99.99% (1 of 8,413) |
| PyTorch | Xeon 2.0 GHz, 2 vCPU | FP32 | 3.0 MB | 9.02 (14.30) | 11.43 | 0.8172 | – |
| ONNX Runtime | Xeon 2.0 GHz, 2 vCPU | FP32 | 5.8 MB | 4.80 (5.71) | 7.96 | 0.8172 | 100% |

- TensorRT FP16 runs the model 3× faster than PyTorch with no measurable accuracy cost. On CPU, ONNX Runtime is
  ~1.9× faster than PyTorch.
- With TensorRT, image loading and preprocessing take ~2.5 of the 3.2 ms. The v0.3 pipeline will batch tiles to
  reduce this.
- Here the baseline scores F1 0.8172; in the November run it scored 0.8139, with the same weights and split.
  A second session on the same day gave 0.8172 again, so the shift comes from the Colab environment (likely
  image libraries, not logged in November). Later runs log `pip freeze`
  ([experiment 5b](docs/EXPERIMENTS.md#5b-the-baseline-score-depends-on-the-session)).

## Limitations

- **Source-photo leakage (confirmed).** SDNET2018 has 230 source photos, and the random split puts patches of
  all 230 in train, val and test. Every number above comes from photos the model trained on. Notebook 05 retrains
  on a per-photo split ([experiment 6](docs/EXPERIMENTS.md#6-source-photo-leakage-check-scriptscheck_splitpy)).
- **Surface tags.** In the random split the 13,620 deck patches are tagged `unknown`, so per-surface results are
  not reported. The per-photo split tags them `deck`.
- **Scale.** The model only knows SDNET's camera distance; photos taken much closer or farther need resizing.
- **Latency is from a T4**, not a Jetson. The numbers show relative gains, not absolute edge latency.

## Repo layout

```
scripts/prepare_data.py    SDNET2018 -> train/val/test folders (+ split_manifest.csv)
scripts/check_split.py     surface tags + source-photo overlap between splits (CPU)
scripts/evaluate.py        per-class precision / recall / F1 on a split (optional --threshold)
scripts/tune_threshold.py  pick the cracked-class threshold on val, report on test
scripts/show_errors.py     image grids of the most confident missed cracks / false alarms
scripts/export.py          checkpoint -> ONNX (FP32) / TensorRT engine (FP16)
scripts/benchmark.py       latency + accuracy per backend (PyTorch, ONNX Runtime, TensorRT)
notebooks/                 Colab notebooks 01-04
docs/                      experiment log, decisions, reproduction guide, error grids
data/                      (gitignored) raw + processed data
```

## Documentation

- [ROADMAP.md](ROADMAP.md): phases, acceptance criteria, what's next
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): every run with its settings and numbers
- [docs/DECISIONS.md](docs/DECISIONS.md): why the project is built the way it is
- [docs/REPRODUCE.md](docs/REPRODUCE.md): running the notebooks, Drive layout, troubleshooting
