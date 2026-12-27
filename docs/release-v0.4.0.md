Crack classifier weights for `crackdet` / `detect.py`: YOLOv8n-cls (1.44M parameters, 224 px input), trained on
SDNET2018 with the per-photo split (`runs/baseline_grouped`, notebook 05).

## Files

| File | What | SHA-256 |
|---|---|---|
| `best.pt` | PyTorch checkpoint (Ultralytics 8.4.210) | `292adbefc3dc4ab50c00ef1f7a1fbb7794f81f3ea75ebea1fa9843eb6c7c6026` |
| `best.onnx` | ONNX, FP32, dynamic batch and size (opset 18) | `8544203b05315c514b529eed521aebfcfd0d77072e78e14b29b9075f777050d6` |
| `threshold.json` | val-tuned thresholds; `--profile sensitive` uses 0.07 (recall ≥ 0.90 on val) | `b62454bd2b8d9d4349c5b097553485fc8f1849c4b2f94bc7b4508ee1c59d0f9b` |

TensorRT engines are tied to one GPU and TensorRT version, so none is shipped; build one with
`python scripts/export.py --weights best.pt --formats engine --dynamic --batch 64` (add `--fp32-engine` to match
PyTorch exactly, experiment 12).

## Use

```bash
pip install -e ".[onnx]"
crackdet-detect --input photo.jpg --weights best.onnx                       # default threshold 0.5
crackdet-detect --input photo.jpg --weights best.onnx --profile sensitive --threshold-json threshold.json
```

## Numbers (from the repo's experiments)

- Cracked-class F1 on 32 test photos never seen in training (7,794 patches): **0.835**, 95% interval over photos
  0.80–0.87 (precision 0.906, recall 0.775). Sensitive threshold 0.07: recall 0.930, precision 0.453.
- On 5 hand-marked open-licence photos (128 px cells, default threshold, scale 1): cell recall 0.79, precision 0.70.
- Checked before release: both files reproduce notebook 07's results on the 5 demo photos on CPU (same flagged
  tiles and areas); `best.pt` and `best.onnx` tile scores differ by at most 0.0001.

## Limits

Patch classifier, not a segmenter: localisation comes from 256 px tiles. It only knows SDNET2018's camera
distance (use `--scale` for distant or very close shots) and has not been tested on crack-free photos. See the
README's Limitations.

## Licence and attribution

The code is MIT. These weights are derived from SDNET2018, licensed CC BY 4.0 by its authors; when you use them,
credit the dataset:

> Maguire, M., Dorafshan, S., & Thomas, R. J. (2018). SDNET2018: A concrete crack image dataset for machine
> learning applications. Utah State University. https://doi.org/10.15142/T3TD19

Ultralytics, used for training and inference, is licensed AGPL-3.0; using these weights through Ultralytics is
subject to its terms.
