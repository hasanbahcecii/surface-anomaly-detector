# Experiment log

Every run here used the same seed-42 split (test: 8,413 patches, 1,271 cracked) unless noted. Runs and their
outputs live on Google Drive under `MyDrive/surface-anomaly-detector/runs/<name>/`. Metrics are for the
**cracked** class on the **test** split. Thresholds are always chosen on val.

| # | Date | Run | Change vs baseline | F1 (argmax) | P / R | False alarms @ 90% recall | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | 2026-11-11 | `baseline` | — (yolov8n-cls, 224px) | **0.814** | 0.905 / 0.740 | 869 | default model |
| 2 | 2026-11-11 | threshold sweep | threshold only | 0.815 (t=0.465) | 0.894 / 0.748 | — | argmax kept |
| 3 | 2026-12-26 | `v2_256_os2` | 256px + cracked ×2 in train | 0.803 | 0.852 / 0.759 | 1,055 | rejected |
| 4 | 2026-12-27 | export + benchmark | ONNX FP32, TensorRT FP16 | 0.8172 / 0.8167 | — | — | adopted for v0.3 |
| 5 | 2026-12-27 | `yolo11n_224` | yolo11n-cls backbone | 0.809 | 0.884 / 0.747 | 1,040 | rejected |
| 5b | 2026-12-27 | `baseline` re-scored | same weights, today's Colab | 0.817 | 0.901 / 0.747 | 1,033 | — |
| 6 | 2026-12-27 | leakage check | none (manifest analysis) | — | — | — | all 230 photos in every split |
| 7 | 2026-12-27 | `baseline_grouped` | per-photo split (notebook 05) | **0.835** (val 0.803) | 0.906 / 0.775 | 1,318 | new headline |
| 8 | 2026-12-27 | bootstrap over photos | none (notebook 06) | 0.835 [0.804, 0.870] | — | — | ±0.03 noise |
| 9 | 2026-12-27 | `detect.py` on demo photos | per-photo model, every backend (notebook 07) | — | — | — | preprocessing-bound |
| 10 | 2026-12-27 | batched preprocessing | `--preprocess fast` (notebook 07 rerun) | — | — | — | 12 MP: 1.9 → 1.3 s on T4 |
| 11 | 2026-12-27 | hand-marked crack cells | 5 demo photos, `--scale` 0.5–3 (notebook 08) | — | — | — | cells, scale 1: P 0.70 R 0.79 F1 0.74 |
| 12 | 2026-12-27 | TensorRT FP16 vs FP32 engine | same model, dynamic batch 64 (notebook 09) | — | — | — | FP32 = PyTorch (max diff 0.0001) |

## 1. Baseline — `baseline` (notebook 01)

- yolov8n-cls (1.44M params) pretrained on ImageNet, 30 epochs, imgsz 224, batch 128, AdamW lr 0.001667
  (chosen by Ultralytics 8.4.210 `optimizer=auto`), Colab T4, 2.07 h. Val top-1 0.947, no early stop.
- Test: accuracy 0.949; cracked P 0.905, R 0.740, F1 0.814. Confusion: 940 found, 331 missed, 99 false alarms.
- Majority-class reference: accuracy 0.849 with F1 0. Accuracy alone says little on this data.

## 2. Threshold sweep (`scripts/tune_threshold.py`)

| Point | Threshold | P | R | F1 | Missed | False alarms |
|---|---|---|---|---|---|---|
| Argmax | 0.500 | 0.905 | 0.740 | 0.814 | 331 | 99 |
| F1-optimal | 0.465 | 0.894 | 0.748 | 0.815 | 320 | 113 |
| Val recall ≥ 0.90 | 0.095 | 0.568 | 0.898 | 0.696 | 130 | 869 |

Val and test agree closely. 26% of cracked patches (331) score below 0.5 and 10.5% (134) below 0.1, so recall
bought by the threshold is expensive (~9× false alarms). Argmax stays the default; the high-recall point becomes an opt-in profile.

## 3. 256px + cracked oversampling — `v2_256_os2` (notebook 02)

- Hypothesis: native 256px keeps hairline cracks; doubling cracked train patches (ratio 0.15 → 0.26) pushes
  recall.
- Same optimizer (pinned explicitly after Ultralytics 8.4.260 changed `auto` to MuSGD lr 0.01), seed, epochs.
  2.59 h, val top-1 0.942.
- Test at argmax: P 0.852, R 0.759, F1 0.803 (+25 cracks found, +68 false alarms). F1-optimal 0.804. At 90%
  recall: 1,055 false alarms vs 869.
- Result: the operating point moved, but cracks are not ranked better. **Rejected.**

### Error review (same run, `scripts/show_errors.py`)

Of the v2 model's 32 most confident misses (P(cracked) < 0.03), most show no visible crack (plain texture, pores, spalling).
Many of the most confident false alarms (P > 0.92) show an obvious crack. This suggests label noise limits the score (a hypothesis until a relabelled sample measures it), so more model
tuning is not worth it now. Only 6 of 1,271 cracked patches score below 0.01. Grids: `docs/v2_*.png`.

## 4. Export and benchmark (notebook 03)

Baseline weights, imgsz 224, batch 1, median over 500 patches (200 on CPU). Ultralytics 8.4.210, torch 2.14.1,
ONNX Runtime 1.30, TensorRT 11.5.

| Backend | Device | Model ms | End-to-end ms | F1 | Agreement with PyTorch |
|---|---|---|---|---|---|
| PyTorch FP32 | T4 | 2.31 | 5.50 | 0.8172 | — |
| ONNX Runtime FP32 (CUDA) | T4 | 1.95 | 4.42 | 0.8172 | 100% |
| TensorRT FP16 | T4 | 0.77 | 3.23 | 0.8167 | 99.99% |
| PyTorch FP32 | Colab CPU (2 vCPU) | 9.02 | 11.43 | 0.8172 | — |
| ONNX Runtime FP32 | Colab CPU (2 vCPU) | 4.80 | 7.96 | 0.8172 | 100% |

Open point: the baseline scores 0.8172 here against 0.8139 in November with the same weights and split.
Ultralytics and torch versions match; Python went from 3.13.16 to 3.13.18, and image-library versions were not
logged, so the cause is unknown. Run 5 re-scored the baseline in a second session the same day and got 0.8172
again, so the November value is the outlier (see run 5b). From v0.2.1 on, every run saves `pip freeze` next to its metrics.

## 5. YOLO11n backbone — `yolo11n_224` (notebook 04)

Same recipe as run 1 with `yolo11n-cls.pt` (1.53M params, 6% more than yolov8n-cls), AdamW set explicitly,
no oversampling. 30 epochs in 2.10 h, best epoch 28, val top-1 0.946 (baseline 0.947). The baseline was
re-scored in the same session (`runs/yolo11n_224/baseline_same_session/`).

| Model | val F1 argmax | val F1 best | test P | test R | test F1 | Missed | False alarms | @90% recall: thr / P / false alarms |
|---|---|---|---|---|---|---|---|---|
| baseline (Nov session) | — | — | 0.905 | 0.740 | 0.814 | 331 | 99 | 0.095 / 0.568 / 869 |
| baseline (today) | 0.810 | 0.814 (t 0.355) | 0.901 | 0.747 | 0.817 | 321 | 104 | 0.085 / 0.525 / 1,033 |
| yolo11n_224 | 0.806 | 0.807 (t 0.480) | 0.884 | 0.747 | 0.809 | 322 | 125 | 0.095 / 0.523 / 1,040 |

- **Adoption rule** (ROADMAP): val F1 ≥ baseline + 0.01. yolo11n is 0.004 *below* at argmax and 0.007 below at
  each model's F1-optimal threshold. **Rejected**; latency was not measured because the accuracy gate failed.
- Same recall, 21 more false alarms on test, and a slightly larger model. Consistent with D7: a newer backbone
  does not get past the same labels.

### 5b. The baseline score depends on the session

Same weights, same code, same commands, same seeded split (`prepare_data.py` sorts files before a seeded shuffle):

- Test F1 0.8139 (November) vs 0.8172 (both 2026-12-27 sessions). 10 fewer misses, 5 more false alarms.
- The high-recall point moved more: the val-tuned threshold went 0.095 → 0.085, and false alarms at ~90% test
  recall went 869 → 1,033. Probabilities near the decision boundary shifted, not just rounding.
- Candidate causes, neither verified: (a) the Colab image changed (image libraries were not logged in November);
  (b) the split itself changed. Notebooks 01–04 move the unzipped `Decks/`, `Pavements/`, `Walls/` folders with
  `mv` into a `data/raw` that does not exist yet, so the first folder found *becomes* `data/raw` and its patches
  get the tag `unknown` (decks in November, walls in the first notebook 05 attempt). The random split is
  stratified by surface tag, so a different first folder gives a different split. (b) can be checked by
  re-running the random split and comparing it with the November `split_manifest.csv`. Two consequences: (1) every run logs `pip freeze` from v0.2.1; (2) a threshold
  is tied to the environment it was tuned in, so the v0.3 release ships the threshold together with the
  environment it was tuned in and compares models only within one session.

## 6. Source-photo leakage check (`scripts/check_split.py`)

Run on the November `split_manifest.csv` (random split, seed 42):

- 56,092 patches; 56,042 stems read as `<photo>-<patch>`. The other 50 look like `027-1_2` (same photo `027`);
  the photo-ID rule now accepts them.
- **230 (surface, photo) keys**: 104 pavement, 72 wall, 54 deck, median 252 patches per photo. This matches the
  230 photos (54 decks, 72 walls, 104 pavements) that SDNET2018 was cut from.
- **All 230 photos have patches in more than one split.** 100% of val (8,407) and test (8,406) patches share a
  photo with train (the 7 patches named like `027-1_2` were not counted).
- 225 of 230 photos contribute both cracked and uncracked patches, so a per-photo split cannot split by label;
  it stratifies by surface and balances the crack ratio instead.
- `unknown` = the Kaggle mirror's top-level `Cracked/` (2,025) and `Non-cracked/` (11,595) folders: 13,620
  patches, the SDNET2018 deck count. The per-photo split tags them `deck`.

Consequence: every test number so far (runs 1–5) measures patches from photos seen in training. Neighbouring
patches share lighting, texture and often the same crack, so these scores are likely optimistic. Model comparisons
among runs 1–5 are still fair (same split), but the headline needs the per-photo split (run 7, D12).

## 7. Baseline on a per-photo split — `baseline_grouped` (notebook 05)

`prepare_data.py --group-by-source`: per surface, whole photos are assigned to train/val/test; out of 2,000 seeded
shuffles the one closest to 70/15/15 patches and to the surface's crack ratio is kept, and the script asserts that
no photo is in two splits.

First attempt (2026-12-27) stopped during training: `Walls/` had become `data/raw`, and a rule that tagged
top-level folders as `deck` tagged the walls as decks (deck 31,758 = 13,620 + 18,138). The rule is gone; the
notebook now unzips into a fresh folder that becomes `data/raw` (and re-downloads if an old `data/raw` lacks a
surface folder), rebuilds the split on every run so a stale manifest is never checked, `prepare_data.py --group-by-source` exits if any image has no
surface tag, and the notebook asserts deck 13,620 / pavement 24,334 / wall 18,138 and 230 photos.

Second attempt: data/raw rebuilt, counts and 230 photos asserted, 0 photos shared. Split: train 39,514, val 8,784,
test 7,794 patches (1,173 cracked, 15.1%). Photos (deck / pavement / wall): train 38 / 73 / 51, val 9 / 16 / 11,
test 7 / 15 / 10 (printed by notebook 06, which rebuilt the identical split). Same recipe as run 1, AdamW explicit.
30 epochs in 1.95 h, best val top-1 0.946 (epoch 27). `pip_freeze.txt` saved next to the run.

| Split | Val F1 (argmax) | Test P | Test R | Test F1 | Acc | Missed | False alarms | @90% val recall: thr / test R / P / false alarms |
|---|---|---|---|---|---|---|---|---|
| random (Nov) | — | 0.905 | 0.740 | 0.814 | 0.949 | 331 | 99 | 0.095 / 0.898 / 0.568 / 869 |
| random (Dec) | 0.810 | 0.901 | 0.747 | 0.817 | 0.949 | 321 | 104 | 0.085 / 0.899 / 0.525 / 1,033 |
| **per photo** | **0.803** | 0.906 | 0.775 | **0.835** | 0.954 | 264 | 94 | 0.070 / 0.930 / 0.453 / 1,318 |

F1-optimal on val: t 0.340, val F1 0.809, test F1 0.827 (221 missed, 178 false alarms), below argmax on test.
Cracked patches below P 0.5 / 0.1 / 0.01: 264 / 110 / 6 of 1,173 (random split v2 model: 26% / 10.5% / 6).

Reading:
- **No measurable inflation from the leakage.** Val F1 0.810 → 0.803 (−0.007), test 0.817 → 0.835 (+0.018).
  The two test sets differ, so these are not paired comparisons.
- **The per-photo val/test gap (0.032) is larger than the effect of the re-split.** With 32 test photos, a
  single split's F1 carries a few points of photo-level noise, and thresholds shift between photo sets (90% val
  recall → 93% test recall). Next: a bootstrap interval over photos, using per-patch scores saved by
  `evaluate.py`.
- The share of very confident misses is unchanged (6 below 0.01), consistent with label noise (D7).
 Expect about 32–35 test photos, so the test F1 will be noisier than before. Results
pending.

## 8. Bootstrap interval over photos (notebook 06)

Notebook 06 rebuilt the per-photo split (byte-identical manifest to run 7), saved per-patch scores of
`baseline_grouped` with `evaluate.py --save-scores` (val F1 0.8030, test F1 0.8355: same as run 7), and ran
`scripts/bootstrap_f1.py`: 1,000 resamples of whole photos within each surface, percentile intervals.

| Split | Photos | Threshold | Precision | Recall | F1 (sd) |
|---|---|---|---|---|---|
| test | 32 | argmax | 0.906 [0.876, 0.932] | 0.775 [0.723, 0.836] | 0.835 [0.804, 0.870] (0.017) |
| val | 36 | argmax | 0.890 [0.861, 0.919] | 0.732 [0.688, 0.775] | 0.803 [0.773, 0.831] (0.016) |
| test | 32 | 0.07 | 0.453 [0.399, 0.513] | 0.930 [0.904, 0.955] | 0.609 [0.557, 0.663] (0.027) |

Reading:
- One split's F1 is known to about ±0.03 (95%). The val/test gap of 0.032 is about 1.4 standard deviations of
  the difference (sd ≈ 0.023 for two independent sets of photos), so it is consistent with photo-sampling noise.
- The random-split scores (0.814–0.817) fall inside the per-photo test interval: the leakage effect, if any, is
  smaller than the noise of a 32-photo test set.
- Recall varies more across photos than precision (sd 0.029 vs 0.014): some photos' cracks are much harder.
- The ROADMAP adoption rule (+0.01 val F1) is below this noise on unpaired numbers. Future comparisons score
  both models on the same photos and bootstrap the *difference* (paired), which cancels the photo effect (D13).

## 9. `detect.py` on the demo photos, every backend (notebook 07)

`baseline_grouped` exported with a dynamic batch: ONNX FP32 (5.8 MB) and TensorRT 11.5 FP16 (4.0 MB, built in
83 s; ModelOpt AutoCast converted 96/96 nodes to FP16; the install downgraded onnxruntime-gpu to 1.30, which still
ran on CUDA). Five photos from `assets/photos/` (2000 px long side; 870 tiles in total), tile 256, stride 128,
batch 64, Colab T4 + 2 vCPU Xeon 2.0 GHz. Timings exclude the one-off warm-up (0.2–2.8 s per process).

**Agreement with PyTorch (same tiles):**

| Backend | Max tile-score difference | Flagged-tile differences (5 photos) | 12 MP photo flagged |
|---|---|---|---|
| ONNX Runtime CUDA | 0.0000 | 0 | 264 (same) |
| TensorRT FP16 | **0.0272** | 0 | 266 vs 264 |
| PyTorch CPU | 0.0000 | 0 | 264 |
| ONNX Runtime CPU | 0.0001 | 0 | 264 |

ONNX meets the v0.3 target (≤ 0.01); TensorRT FP16 does not (0.027), although it flagged the same tiles on all
five photos and 2 more of 713 on the 12 MP photo. An FP32 engine would show whether FP16 alone explains it.

**Throughput:**

| Backend | Demo photos: tiles/s | ms per 2000 px photo | 12 MP photo (713 tiles): model s / total s | tiles/s |
|---|---|---|---|---|
| PyTorch, T4 | 657 | 380 | 1.09 / 1.80 | 655 |
| ONNX Runtime CUDA, T4 | 297 | 703 | 1.65 / 2.18 | 432 |
| TensorRT FP16, T4 | 764 | 336 | 1.50 / 2.14 | 475 |
| PyTorch, CPU | 109 | 1,706 | 8.28 / 8.90 | 86 |
| ONNX Runtime, CPU | 114 | 1,675 | 5.77 / 6.44 | 123 |

Reading:
- **On GPU the network is not the bottleneck.** In v0.2 TensorRT ran the network in 0.77 ms per patch vs 2.31 ms
  for PyTorch, yet here all GPU backends land at 300–760 tiles/s and TensorRT is slower than PyTorch on the
  12 MP photo. "Model" time in `detect.py` includes Ultralytics' per-tile preprocessing (numpy → PIL → resize
  256→224 → tensor) on 2 vCPUs, about 1.3–1.5 ms per tile, which caps every backend near 700 tiles/s. A
  batched preprocessing path (resize all tiles at once, then call the backend) is the next speed-up.
- On CPU, ONNX Runtime is 1.4× faster than PyTorch on the 12 MP photo; a phone photo takes ~6.4 s on 2 vCPUs.

**What the model flags (PyTorch, threshold 0.5):** bridge pier close-up 55.1% of the area (3 regions), same pier
from farther away 6.6%, wall 15.0%, pavement 1.8%, CC0 texture 72.0%. The sensitive profile (threshold 0.07)
flags 40–91%. The upscaled 12 MP version of the close-up flags 38.4% vs 55.1% at native size: the output depends
on scale, as expected. Whether the flagged areas are the cracks is judged from the overlays and, for numbers, from
hand-marked cracks (ROADMAP).

**Overlays, by eye** (embedded in notebook 07 as saved by Colab in commit 7486335; not yet scored against hand marks):
- *Bridge pier, close-up:* the band with many vertical cracks is flagged almost entirely, as it should be. Some
  tiles on the smooth band above, which has formwork lines but no visible cracks, are flagged too (probable false
  alarms), plus one weak region (0.53) at the top edge.
- *Same pier, farther away:* the same cracks are now thin; only two small clusters in the middle are flagged and
  most cracks on the left are missed. Consistent with the scale limitation: try `--scale` > 1.
- *Wall:* the single fine crack is followed tile by tile across the photo, with little else flagged. Best case.
- *Pavement:* only a short middle part of the long crack is flagged. Near the camera the crack is wide and full
  of gravel (unlike SDNET's cracks); far away it is a few pixels wide. With perspective, no single scale fits.
- *CC0 texture:* the crack network is flagged widely, including some crack-free plates between cracks; the
  128 px tile grid is coarse for a dense network.

So the pipeline localises cracks when the photo's scale is close to SDNET's (close-up pier, wall) and degrades
predictably with distance and perspective. Next: a `--scale` sweep on photos 2 and 4, then hand-marked tile
labels for numbers.

## 10. Batched preprocessing (`--preprocess fast`, notebook 07 rerun)

The fast path resizes each batch of 64 tiles at once (torchvision uint8 bilinear + antialias on the CPU, which
matches PIL's BILINEAR within 2 grey levels) and calls the Ultralytics backend directly. The reference is
PyTorch on the T4 with Ultralytics' own per-tile preprocessing (`pt_gpu_ref`). Same session, same exports as
experiment 9 (rebuilt).

**Agreement with the reference (5 demo photos, 870 tiles):**

| Backend (fast path) | Max tile-score difference | Flagged-tile differences |
|---|---|---|
| PyTorch T4 / ONNX CUDA / PyTorch CPU / ONNX CPU | 0.0078 | 0 |
| TensorRT FP16 | 0.0265 | 1 (wall: 25 vs 24) |

The preprocessing change costs at most 0.008 (within the 0.01 target); TensorRT FP16's gap is unchanged from
experiment 9, so it comes from FP16, not from preprocessing.

**12 MP photo (713 tiles):**

| Backend | Model s (incl. preprocessing) | Total s | Tiles/s | Exp. 9 total s |
|---|---|---|---|---|
| PyTorch T4, reference path | 1.28 | 1.91 | 556 | 1.80 |
| PyTorch T4, fast | 0.74 | **1.28** | 958 | — |
| ONNX Runtime CUDA, fast | 1.22 | 1.75 | 585 | 2.18 |
| TensorRT FP16, fast | **0.67** | 1.39 | **1,071** | 2.14 |
| PyTorch CPU, fast | 6.77 | 7.32 | 105 | 8.90 |
| ONNX Runtime CPU, fast | 5.21 | **5.78** | 137 | 6.44 |

Reading:
- On the 12 MP photo the fast path halves the model step on GPU (PyTorch 1.28 → 0.74 s, TensorRT 1.50 → 0.67 s)
  and saves 10–18% on CPU. TensorRT is now the fastest network step, as expected from v0.2.
- On the 2000 px demo photos (150–225 tiles, 3–4 batches) per-photo times are noisy and show no clear gain.
- What is left on GPU is mostly outside the network: the CPU resize of 713 tiles on 2 vCPUs, and ~0.6 s of
  tiling (copying 713 padded tiles), stitching and region finding. Resizing the whole image once by 224/256 and
  tiling at 224/112 would remove the per-tile resize, but changes the resampling and needs its own agreement
  check. Not needed for v0.3: a 12 MP photo now takes 1.3 s on a T4 and 5.8 s on 2 CPU cores.

## 11. Hand-marked crack cells and a `--scale` sweep (notebook 08)

The repository owner marked, on each of the 5 demo photos, every 128 px cell a visible crack passes through
(`tools/label_cells.html`, without looking at model output; 299 of 1,008 cells cracked; `assets/labels/`).
`scripts/eval_cells.py` averages the per-photo model's heatmap (`runs/baseline_grouped`, PyTorch on a T4) over
each cell and compares it with the marks. AP is threshold-free; "pooled" sums all cells.

**Threshold 0.5 (default profile):**

| Scale | Pooled P | Pooled R | Pooled F1 | Pooled AP | bridge close F1 | bridge wide F1 | wall F1 | pavement F1 | texture F1 |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.478 | 0.729 | 0.577 | 0.506 | 0.505 | – (R 0) | 0.400 | 0.533 | 0.707 |
| 0.75 | 0.601 | 0.823 | 0.695 | 0.722 | 0.667 | 0.320 | 0.630 | 0.348 | 0.789 |
| **1** | 0.701 | 0.786 | **0.741** | 0.819 | 0.747 | 0.511 | 0.756 | 0.300 | 0.794 |
| 1.5 | 0.804 | 0.729 | **0.765** | 0.844 | 0.769 | 0.655 | **0.857** | – (R 0) | 0.816 |
| 2 | 0.888 | 0.635 | 0.741 | **0.872** | **0.829** | **0.724** | 0.600 | – (R 0) | 0.758 |
| 3 | 0.740 | 0.495 | 0.593 | 0.748 | 0.797 | 0.700 | 0.258 | 0.148 | 0.595 |

Best AP per photo: bridge close 0.932 at scale 3 (0.809 at 1), bridge wide 0.869 at 2 (0.846), wall 0.981 at 1,
pavement 0.686 at 0.5 (0.427), texture 0.977 at 3 (0.876).

**Sensitive threshold (0.07):** pooled recall 0.99–1.00 at every scale, precision 0.38–0.45 (F1 0.55–0.62).
It finds nearly every marked cell and flags about twice as many, as on the SDNET test split (R 0.93, P 0.45).

Reading:
- **At the default scale the pipeline does what v0.3 asked:** flagged cells cover 79% of the marked crack cells
  and 70% of the flagged cells are marked (pooled F1 0.741, AP 0.819). The wall's single crack is found entirely
  (R 1.00, AP 0.981); the far bridge (R 0.34) and the pavement (R 0.18) are the weak cases.
- **Cell precision has a ceiling at scale 1:** a 256 px tile spans 2 × 2 cells, so the cells next to a crack get
  part of its score. The wall shows it: every crack cell found, precision 0.61, because the neighbours light up.
- **Scale > 1 does two things.** It makes thin cracks wider (the far bridge's recall rises 0.34 → 0.60 at scale
  2), and it makes the heatmap finer, since a tile then covers 256/scale original pixels. Finer heatmaps rank
  cells better (AP rises on 3 of 5 photos up to scale 2–3; overlays at scale 3 follow single cracks), but the
  cell *mean* thins out, so at a fixed 0.5 threshold recall falls (texture 0.87 → 0.42 at scale 3). Part of that
  fall is the mean-per-cell scoring, not the model; a max-per-cell variant was not run.
- **Too much upscaling invents cracks:** the wall at scale 3 (AP 0.20) and the pavement at 1.5–3 — magnified
  plaster grain and aggregate look like cracks to a 256 px patch classifier.
- **The pavement has no good scale** (best F1 0.53 at 0.5): perspective makes its crack a few pixels wide far
  away and a gravel-filled gap near the camera, unlike SDNET's patches. At 0.5 the middle is found; neither end.
- **No single scale wins everywhere.** Scale 1.5 has the best pooled F1 (0.765 vs 0.741) and 2 the best pooled
  AP (0.872 vs 0.819), but both lose the pavement entirely and 2 halves the wall's recall. With 5 photos and one
  labeller, these differences are suggestive, not established. Decision D14: keep scale 1 as the default.

Caveats: 5 photos and one labeller; cells of a photo are not independent; pooled AP mixes photos whose score
scales differ; the photos were chosen because they show cracks, so false alarms on clean concrete are not tested.

## 12. TensorRT FP16 vs FP32 engine (notebook 09)

Experiments 9–10 left the TensorRT FP16 engine 0.027 away from PyTorch (target 0.01). Notebook 09 builds the
per-photo model's dynamic-batch engine (max batch 64, TensorRT 11.5, T4) twice — FP16 (`quantize=16`, ModelOpt
AutoCast converted 96/96 nodes) and FP32 (`--fp32-engine`; 8.0 MB vs 3.9 MB) — and runs all four backends on
the 5 demo photos at `--scale` 1 and 2 (4,590 tiles).

**Against PyTorch with the same (fast) preprocessing** — only the network arithmetic differs:

| Backend | Scale | Tiles | Max score diff | 99th pct | Mean | Decisions changed (0.5) |
|---|---|---|---|---|---|---|
| TensorRT FP32 | 1 | 870 | **0.0001** | 0.0000 | 0.00000 | **0** |
| TensorRT FP32 | 2 | 3,720 | **0.0001** | 0.0000 | 0.00000 | **0** |
| TensorRT FP16 | 1 | 870 | 0.0242 | 0.0112 | 0.00129 | 2 |
| TensorRT FP16 | 2 | 3,720 | 0.0314 | 0.0142 | 0.00181 | 3 |

**Against PyTorch with Ultralytics' own preprocessing** (the reference of experiments 9–10): FP32 0.0078 / 0.0084
— exactly the fast preprocessing's own difference — and FP16 0.0236 / 0.0303 (2 and 4 decisions changed).

**Speed** (model step incl. preprocessing): over the 3,720 scale-2 tiles, PyTorch 761 tiles/s, TensorRT FP16
1,152, FP32 1,016 (PyTorch with Ultralytics' preprocessing: 480). A single 12 MP run gave FP16 0.58 s, FP32
1.01 s, PyTorch 0.68 s; one-image timings vary by ±30% between runs (experiments 9–10), so the 3,720-tile
totals are the better estimate.

Reading:
- **The whole TensorRT gap is FP16 rounding.** The FP32 engine reproduces PyTorch to 0.0001 on every tile, so
  TensorRT itself, the dynamic batch and the fast preprocessing add nothing.
- **FP16's cost is small and located:** 99% of tiles move by less than 0.015; 5 of 4,590 decisions flip (about
  1 in 1,000), all tiles that sit next to the 0.5 threshold.
- **FP16's gain is also small here:** about 13% more tiles/s than FP32 in the network step, and less end to end,
  because tiling, the CPU resize and stitching take about half of a 12 MP photo's time.
- The v0.3 agreement criterion is met with the FP32 engine. Decision D15 sets which precision is the default.

