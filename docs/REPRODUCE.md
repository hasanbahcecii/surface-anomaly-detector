# Reproducing the results on Google Colab

Everything that needs a GPU runs in the notebooks under `notebooks/` on a free Colab T4. Nothing needs a local GPU.

## One-time setup

1. **Kaggle API key**: kaggle.com → Settings → API → *Create New Token*.
2. **Colab secrets**: in any notebook, open the key icon in the left sidebar and add `KAGGLE_USERNAME` and
   `KAGGLE_KEY`, both with *Notebook access* on. The first time a notebook reads them, Colab asks you to grant
   access; answer quickly or the cell fails with a `TimeoutException` (just re-run it).
3. **Google Drive**: the notebooks mount Drive and write everything to `MyDrive/surface-anomaly-detector/`.

Never paste the key into a cell or commit a `kaggle.json`; `.gitignore` excludes it.

## Notebooks

| Notebook | What it does | Time on T4 | Writes to Drive |
|---|---|---|---|
| `01_train_baseline_colab.ipynb` | download, split, train baseline, evaluate, tune threshold | ~2.5 h | `runs/baseline/` |
| `02_improve_recall_colab.ipynb` | v2 run: 256px + cracked oversampling, error grids | ~3 h | `runs/v2_256_os2/` |
| `03_export_benchmark_colab.ipynb` | ONNX + TensorRT export, GPU and CPU benchmark | ~15 min | `export/` |
| `04_yolo11n_colab.ipynb` | yolo11n-cls side run, re-scores the baseline in one session | ~2.5 h | `runs/yolo11n_224/` |
| `05_grouped_split_colab.ipynb` | per-photo split + baseline retrain, logs `pip freeze` | ~2.5 h | `runs/baseline_grouped/` |
| `06_bootstrap_colab.ipynb` | same split, per-patch scores, 95% interval over photos | ~10 min | `runs/baseline_grouped/` (`*_scores.csv`, `ci_*.json`) |
| `07_detect_demo_colab.ipynb` | dynamic-batch ONNX/TensorRT export, `detect.py` on `assets/photos` per backend | ~15 min | `detect/` (overlays, JSON, exports) |
| `08_cells_scale_colab.ipynb` | `scripts/eval_cells.py` on the labelled photos (`assets/labels/`) at several `--scale` values | ~5 min | `cells/` (CSV, JSON, overlays) |
| `09_trt_fp32_colab.ipynb` | FP16 and FP32 TensorRT engines vs PyTorch on the demo photos (scale 1 and 2), 12 MP timing | ~10 min | `trt_precision/` (JSON per backend) |

Each notebook: **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. Notebooks 02–05 need the
baseline run on Drive; notebook 05's comparison table also reads `runs/yolo11n_224/`.

Drive layout after all runs:

```
MyDrive/surface-anomaly-detector/
  split_manifest.csv    which source file went to which split (notebook 01)
  runs/baseline/        weights/best.pt, test_metrics.json, test_metrics_tuned.json, threshold.json,
                        threshold_curve.png, errors/ (written by notebook 02)
  runs/v2_256_os2/      weights/, test_metrics.json, threshold.json, threshold_curve.png, errors/
  runs/yolo11n_224/     same files + baseline_same_session/
  runs/baseline_grouped/  same files + split_manifest.csv, leakage_report.json, pip_freeze.txt
  leakage_report.json   check_split.py on the November manifest (experiment 6)
  export/               best.onnx, best.engine, bench_gpu.json, bench_cpu.json
```

## Scripts (also usable outside Colab)

Install, then get the data (needs `~/.kaggle/kaggle.json` or the `KAGGLE_USERNAME` / `KAGGLE_KEY` environment
variables). After unzipping, move the extracted folders under `data/raw/`, as the notebooks do:

```bash
pip install -r requirements.txt onnx onnxslim onnxruntime
kaggle datasets download -d aniruddhsharma/structural-defects-network-concrete-crack-images -p data/ --unzip
python scripts/prepare_data.py --src data/raw --out data/processed --seed 42
```

Evaluation (runs on CPU, slowly, if there is no GPU):

```bash
python scripts/evaluate.py --weights best.pt --data data/processed --split test --imgsz 224
python scripts/tune_threshold.py --weights best.pt --data data/processed --out-dir out/ --imgsz 224
python scripts/show_errors.py --weights best.pt --data data/processed --out-dir out/errors --imgsz 224
```

Export and benchmark on CPU only (TensorRT needs an NVIDIA GPU):

```bash
python scripts/export.py --weights best.pt --formats onnx --device cpu --imgsz 224
python scripts/benchmark.py --weights best.pt best.onnx --data data/processed --device cpu --n 200
```

With a GPU (as in notebook 03): install `onnxruntime-gpu` instead of `onnxruntime`, then

```bash
python scripts/export.py --weights best.pt --formats onnx engine --imgsz 224
python scripts/benchmark.py --weights best.pt best.onnx best.engine --data data/processed --device 0
```

## Troubleshooting

- **Training resumes after a disconnect**:
  - Notebooks 02 and 04: re-run section 1, set `RESUME = True` in the training cell, run it.
  - Notebook 01: re-run sections 1–3, **skip** the training cell (it would start over), set `RESUME = True` in
    the resume cell below it, and run that.
- **`assert ultralytics.__version__ == "8.4.210"` fails**: a newer version was imported before pip downgraded it.
  Runtime → Restart session, then Run all.
- **Colab shows an old version of a notebook**: Colab caches GitHub notebooks. Open it with a commit hash
  instead of `main`:
  `https://colab.research.google.com/github/hasanbahcecii/surface-anomaly-detector/blob/<commit>/notebooks/<name>.ipynb`
- **"Save a copy in GitHub" from Colab** commits the whole notebook with its outputs ("Created using Colab"). Pull
  before editing locally, or local changes and the Colab save will conflict. It saves the notebook *as it was
  opened*, so a fix pushed to that notebook after you opened it is silently reverted (this happened to notebook
  05's output fix). Re-open the notebook from GitHub before saving if it changed in between.
- **TensorRT export asks for a restart**: usually not needed, because the scripts run as separate processes and
  pick up the new packages. If the export cell fails right after the install, run it once more; restart the
  session only if it still fails.
- **ONNX Runtime on GPU**: the benchmark prints the providers at the end of the ONNX Runtime line (and stores
  them in the JSON). `CPUExecutionProvider` alone means CUDA was not used and the GPU row is not valid.
