# Decisions

Short records of choices that shape the project, newest last. Each states what was decided, why, and what would
change it.

### D1 — Patch classifier, F1 instead of mAP (2026-11-10)
SDNET2018 labels whole 256×256 patches; it has no boxes. A detector can't be trained or scored on it, so the
model is `yolov8n-cls` and the target is cracked-class F1 > 0.75 (replacing mAP@0.5 > 0.75). Localization comes
from tiling in v0.3. *Revisit if* a dataset with boxes or masks is added.

### D2 — YOLOv8-nano (2026-11-10)
The roadmap specified it. It is small (1.44M params), exports cleanly to ONNX/TensorRT through Ultralytics, and
trains in ~2 h on a free T4. Checked against yolo11n-cls in experiment 5 (D10).

### D3 — Train only on Colab (2026-11-10)
Project owner's constraint: no local GPU. Every training, export and GPU benchmark runs in a notebook; local
machines only run CPU smoke tests. Checkpoints go to Google Drive so a disconnect can be resumed.

### D4 — Pin Ultralytics 8.4.210 and the optimizer (2026-12-26)
Ultralytics 8.4.260 changed `optimizer=auto` from AdamW lr 0.001667 to MuSGD lr 0.01, which would have made
runs incomparable. `requirements.txt` pins 8.4.210. Notebooks 02 and 04 set AdamW explicitly and assert the
version. Notebook 01 still uses `optimizer=auto`, which resolves to the same AdamW settings on 8.4.210; it gets the
explicit settings before the v0.2.1 retrain.

### D5 — Default threshold: argmax (0.5) (2026-12-26)
The F1-optimal threshold (0.465) is no better than argmax. The high-recall point (0.095, recall 0.90) costs ~9×
false alarms. v0.3 defaults to 0.5 and offers the high-recall point as an opt-in `sensitive` profile.
Note: `threshold.json` on Drive marks 0.095 as "chosen" because `--policy recall` is the script default; the
pipeline does not read that field as its default.

### D6 — Reject 256px + oversampling (2026-12-26)
Lower F1 at every threshold and more false alarms at 90% recall (experiment 3). The baseline stays the default.

### D7 — Stop model tuning; label noise is the limit (2026-12-26)
The most confident errors are mostly mislabelled patches (experiment 3, error review). Larger models would learn
the same noise. Effort moves to optimization and the pipeline. *Revisit if* the per-photo split (v0.2.1) changes
the picture, or yolo11n is clearly better.

### D8 — Benchmark on Colab T4/CPU instead of a Jetson TX2 (2026-12-27)
No Jetson is available. The T4 numbers show the relative gain from TensorRT; absolute latency on an edge device
will differ. TensorRT engines are not shipped because they only run on the GPU and TensorRT version they were
built with.

### D9 — Check for source-photo leakage before v0.3 (2026-12-27)
Patch names suggest several patches per source photo, and the split is random per patch. Before building on the
current numbers, check the overlap and, if there is any, re-split by photo (ROADMAP v0.2.1).

### D10 — Keep yolov8n-cls; reject yolo11n-cls (2026-12-27)
Val F1 0.806 vs 0.810 for the baseline in the same session, below the +0.01 adoption bar (experiment 5), with
6% more parameters. D2 stands.

### D11 — Compare models only within one session (2026-12-27)
The same baseline weights scored F1 0.8139 in November and 0.8172 in December, and the val-tuned high-recall
threshold moved from 0.095 to 0.085 (experiment 5b). Model comparisons re-score the reference model in the same
session, and every run logs `pip freeze`.

### D12 — Headline metric from a per-photo split (2026-12-27)
All 230 source photos had patches in train, val and test (experiment 6). The random split stays reproducible for
comparing runs 1–5, but the README headline, thresholds and later models use `--group-by-source`. The split is
by photo within each surface, not by label, because 225 photos have both labels. *Revisit if* a single test split
of ~35 photos proves too noisy; then report a bootstrap interval over photos.
*Result (experiments 7–8):* test F1 0.835, 95% interval over photos 0.804–0.870; val F1 0.803. The gap is within
photo-sampling noise.

### D13 — Compare models with a paired bootstrap over photos (2026-12-27)
A 32-photo test split pins F1 down to about ±0.03 (experiment 8), so a +0.01 val F1 rule on unpaired numbers
cannot tell models apart. A new model is adopted only if, scored on the same val photos as the current model,
the bootstrap interval of the F1 *difference* lies above 0. This replaces the +0.01 part of the yolo11n rule;
the latency part stays.

### D14 — Keep `--scale 1` as the default (2026-12-27)
On the 5 hand-marked photos (experiment 11), scale 1 gives pooled cell F1 0.741 / AP 0.819. Scale 1.5 (F1 0.765)
and 2 (AP 0.872) score higher pooled, but each loses the pavement's crack entirely, 2 halves the wall's recall,
and 5 photos with one labeller cannot separate differences this small. The default stays 1; the README advises
1.5–2 for distant shots of thin cracks and 0.5 for close-ups of wide ones. *Revisit if* a labelled set with more
photos (and crack-free ones) shows one scale, or a max over several scales, winning across photos.

### D15 — TensorRT: FP16 stays the default; FP32 is the exact-match option (2026-12-27)
Experiment 12: the FP32 engine matches PyTorch to 0.0001; FP16 differs by up to 0.03 and flips about 1 tile
decision in 1,000 (all next to the threshold), for about 13% more network throughput. FP16 stays the default
of `export.py` because it is what the v0.2 latency table measured and what an edge deployment would use;
`--fp32-engine` is documented for runs that must reproduce PyTorch's scores exactly. The v0.3 criterion is
read as: TensorRT matches PyTorch within 0.01 in FP32; FP16's gap is reported, not hidden. *Revisit if* a use
needs threshold-exact decisions on GPU, or FP16's gap grows on a retrained model.

## Advisor log

External models (e.g. Gemini) review plans and docs. Their suggestions are checked against the repo before use.

| Date | Advisor | Suggestion | Adopted? | Reason |
|---|---|---|---|---|
| 2026-12-27 | Gemini | docs review | — | free API returned 503 / timeouts; fell back to a Sonnet subagent |
| 2026-12-27 | Sonnet subagent | notebook 01 resume steps differ from 02/04 | yes | confirmed in notebook 01 cells 10–11 |
| 2026-12-27 | Sonnet subagent | v0.2.1 re-split must use new run names and keep the old results | yes | notebook 01 overwrites `runs/baseline` |
| 2026-12-27 | Sonnet subagent | fix `unknown` surface before re-splitting | yes | renaming a surface group changes the seeded split; `unknown` = decks confirmed: 13,620 patches, the SDNET2018 deck count (experiment 6) |
| 2026-12-27 | Sonnet subagent | numeric adoption rule, decide on val, measure latency | yes | "clearly higher" was not checkable |
| 2026-12-27 | Sonnet subagent | "a quarter of cracked patches score very low" is false | yes | 10.5% score < 0.1 (notebook 02 cell 4) |
| 2026-12-27 | Sonnet subagent | error grids are from v2, ceiling claim unmeasured | yes | grids relabelled, claim softened to a hypothesis |
| 2026-12-27 | Sonnet subagent | D4 overstated: notebook 01 has no explicit optimizer | yes | true; fixed before retrain |
| 2026-12-27 | Sonnet subagent | CPU-only commands and install steps outside Colab | yes | export/benchmark defaults need a GPU |
| 2026-12-27 | Sonnet subagent | F1 gap cause is unknown, log `pip freeze` | yes | image-library versions were never logged |
| 2026-12-27 | Sonnet subagent | restart advice differs between notebook 03 and REPRODUCE | yes | aligned on "re-run first, restart if it still fails" |
| 2026-12-27 | Sonnet subagent | Drive layout incomplete | yes | added manifest, baseline errors, tuned metrics |
| 2026-12-27 | Sonnet subagent | v0.3 acceptance must check correctness | yes | added stitching tests, backend agreement, hand-marked photos |
