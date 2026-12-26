# surface-anomaly-detector

Crack detection on concrete surfaces (bridge decks, pavements, walls) for construction-tech inspection workflows.
A lightweight YOLOv8-nano model is trained on SDNET2018, optimized for edge inference (ONNX / TensorRT), and run as a
sliding window over large surface images to localize cracks.

> Status: **v0.1 — dataset + baseline** done; next up v0.2 (ONNX / TensorRT). See [ROADMAP.md](ROADMAP.md).

## Dataset

[SDNET2018](https://digitalcommons.usu.edu/all_datasets/48/) — ~56k 256×256 concrete patches labeled cracked / uncracked,
across three surface types. It is **image-level labeled** (no bounding boxes), so the baseline is a patch classifier
(`yolov8n-cls`); localization comes from the sliding-window pipeline in v0.3.

Split: 70 / 15 / 15, stratified by surface × label, seed 42 (`data/processed/split_manifest.csv`).

## Training (Google Colab)

All training runs on Colab — open [`notebooks/01_train_baseline_colab.ipynb`](notebooks/01_train_baseline_colab.ipynb)
(baseline) or [`notebooks/02_improve_recall_colab.ipynb`](notebooks/02_improve_recall_colab.ipynb) (v2: 256px + cracked oversampling); export and latency benchmark: [`notebooks/03_export_benchmark_colab.ipynb`](notebooks/03_export_benchmark_colab.ipynb),
set the runtime to T4 GPU, add `KAGGLE_USERNAME` / `KAGGLE_KEY` as Colab secrets, and run all cells.

## Repo layout

```
scripts/prepare_data.py   SDNET2018 -> YOLO-cls train/val/test folders
scripts/evaluate.py       per-class precision / recall / F1 on a split (optional --threshold)
scripts/tune_threshold.py pick the cracked-class threshold on val, report on test
scripts/show_errors.py    image grids of the worst missed cracks / false alarms
scripts/export.py         checkpoint -> ONNX (FP32) / TensorRT engine (FP16)
scripts/benchmark.py      latency + accuracy per backend (PyTorch, ONNX Runtime, TensorRT)
notebooks/                Colab notebooks
data/                     (gitignored) raw + processed data
```

## Results

Held-out test split (8,413 patches, 15.1% cracked). Trained 30 epochs on a Colab T4 (~2.1 h), imgsz 224.

| Model | Params | Cracked P | Cracked R | **Cracked F1** | Top-1 acc |
|---|---|---|---|---|---|
| Majority class ("never cracked") | – | – | 0.000 | 0.000 | 0.849 |
| yolov8n-cls baseline | 1.44M | 0.905 | 0.740 | **0.814** | 0.949 |

Confusion matrix (rows = true, cols = predicted):

|  | cracked | uncracked |
|---|---|---|
| **cracked** | 940 | 331 |
| **uncracked** | 99 | 7,043 |

### Decision threshold

Thresholds on P(cracked) are chosen on **val** and reported on **test** (`scripts/tune_threshold.py`).
Val and test agree closely, so the chosen points generalize.

| Operating point | Threshold | Test P | Test R | Test F1 | Missed cracks | False alarms |
|---|---|---|---|---|---|---|
| Argmax (default) | 0.500 | 0.905 | 0.740 | 0.814 | 331 | 99 |
| F1-optimal | 0.465 | 0.894 | 0.748 | 0.815 | 320 | 113 |
| High sensitivity (val recall ≥ 0.90) | 0.095 | 0.568 | 0.898 | 0.696 | 130 | 869 |

Takeaway: a threshold alone can't buy recall cheaply. Reaching 90% recall cuts missed cracks from 331 to 130 but
raises false alarms ~9× (99 → 869), because a quarter of the cracked patches get very low scores. Recall has to come
from the model itself (see roadmap), not the threshold.

### Experiment: 256px input + cracked oversampling (rejected)

Notebook 02 retrained the same model at its native 256px with cracked train patches duplicated ×2 (train crack
ratio 0.15 → 0.26); optimizer, seed and epochs unchanged. Same test split:

| Run | Argmax P | Argmax R | Argmax F1 | F1-opt F1 | Missed @ R≈0.90 | False alarms @ R≈0.90 |
|---|---|---|---|---|---|---|
| Baseline (224px) | 0.905 | 0.740 | **0.814** | **0.815** | 130 | **869** |
| v2 (256px, oversample ×2) | 0.852 | 0.759 | 0.803 | 0.804 | 128 | 1,055 |

Oversampling only moved the default operating point (+25 cracks found, +68 false alarms at argmax); it did not make
the model rank cracks better: F1 is lower at every threshold and 90% recall costs more false alarms. The baseline
stays the default model.

### Label noise caps the score

The test errors the model is most sure about (`scripts/show_errors.py`, v2 run) are mostly labelling problems, not
model misses:

- **Missed cracks** (labelled cracked, P(cracked) < 0.03): most show no visible crack, only plain texture, pores,
  holes or spalling. A few have faint hairlines.
- **False alarms** (labelled uncracked, P(cracked) > 0.92): many show an obvious crack.

| Missed cracks (lowest P) | False alarms (highest P) |
|---|---|
| ![missed](docs/v2_missed_cracks.png) | ![false alarms](docs/v2_false_alarms.png) |

So part of the remaining error is label noise in SDNET2018 and F1 around 0.81 is close to what this data lets us
measure. A bigger backbone would mostly learn the same noise, so model work stops here and the baseline goes on to
v0.2.
