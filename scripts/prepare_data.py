"""Prepare SDNET2018 for YOLOv8 classification training.

SDNET2018 ships as 256x256 patches grouped by surface and label:
    D/{CD,UD}  bridge decks   (C = cracked, U = uncracked)
    P/{CP,UP}  pavements
    W/{CW,UW}  walls
Kaggle mirrors sometimes rename these (e.g. Decks/Cracked, Decks/Non-cracked),
so labels are inferred from directory names rather than a fixed layout.

Output (Ultralytics classification layout):
    <out>/{train,val,test}/{cracked,uncracked}/<surface>_<filename>
    <out>/split_manifest.csv   # reproducible record of every file's split

Default split (`random`, used for every run up to v0.2): stratified per patch by (surface, label), so each
split keeps the same mix of decks/pavements/walls and the same crack ratio. SDNET2018 cuts its patches from 230
photos (file stem `<photo>-<patch>`), so this split puts patches of every photo in train, val and test.

`--group-by-source` (v0.2.1): every patch of a (surface, photo) goes to one split. Photos are assigned per
surface; out of --group-trials seeded shuffles, the one closest to the target patch ratios and to the overall crack
ratio is kept. Every image must get a surface tag from its folders (Decks/, Pavements/, Walls/ or D/, P/, W/), and
the script asserts that no (surface, photo) key is in two splits.

The Kaggle zip unzips to Decks/, Pavements/, Walls/. Move them *into* an existing data/raw/ (mkdir first): if
data/raw does not exist, `mv` renames the first folder to data/raw, its patches lose their surface tag, and which
surface that is depends on directory order. The random split then depends on that order too.
--oversample-cracked K writes each cracked *train* image K times (val/test untouched) to counter the ~15% crack ratio;
augmentation makes the copies differ at train time. The split itself does not
depend on K, so val/test are identical across K for the same seed.

Usage:
    python scripts/prepare_data.py --src data/raw --out data/processed
    python scripts/prepare_data.py --src data/raw --out data/processed_os2 --oversample-cracked 2
    python scripts/prepare_data.py --src data/raw --out data/processed_grouped --group-by-source
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # also works without `pip install -e .`

from crackdet.data import collect, grouped_split, stratified_split  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="extracted SDNET2018 root")
    ap.add_argument("--out", type=Path, required=True, help="output dir (YOLO-cls layout)")
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--link", action="store_true", help="symlink instead of copying (saves disk)")
    ap.add_argument("--oversample-cracked", type=int, default=1, metavar="K", help="copies of each cracked train image")
    ap.add_argument("--group-by-source", action="store_true", help="keep all patches of a photo in one split")
    ap.add_argument("--group-trials", type=int, default=2000, help="seeded shuffles tried per surface")
    args = ap.parse_args()

    if abs(sum(args.ratios) - 1.0) > 1e-6:
        ap.error("ratios must sum to 1")
    if args.oversample_cracked < 1:
        ap.error("--oversample-cracked must be >= 1")

    samples = collect(args.src)
    if not samples:
        sys.exit(f"no labeled images found under {args.src}")

    if args.out.exists():
        shutil.rmtree(args.out)

    if args.group_by_source:
        unknown = Counter(str(s[0].parent.relative_to(args.src)) for s in samples if s[1] == "unknown")
        if unknown:
            sys.exit(f"no surface tag for images in {dict(unknown)}: put each surface's folder under --src "
                     "(e.g. data/raw/Decks/Cracked), see the docstring")
        try:
            splits = grouped_split(samples, args.ratios, args.seed, args.group_trials)
        except ValueError as e:
            sys.exit(str(e))
    else:
        splits = stratified_split(samples, args.ratios, args.seed)
    manifest_rows = []
    for split, items in splits.items():
        for path, surface, label in items:
            copies = args.oversample_cracked if split == "train" and label == "cracked" else 1
            for k in range(copies):
                suffix = f"_dup{k}" if k else ""
                dst = args.out / split / label / f"{surface}_{path.stem}{suffix}{path.suffix}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if args.link:
                    os.symlink(path.resolve(), dst)
                else:
                    shutil.copy2(path, dst)
                manifest_rows.append((split, label, surface, str(path.relative_to(args.src)),
                                      str(dst.relative_to(args.out))))

    with open(args.out / "split_manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "label", "surface", "source", "dest"])
        w.writerows(manifest_rows)

    print(f"{len(samples)} images -> {args.out}")
    counts = {split: Counter() for split in splits}
    for split, label, *_ in manifest_rows:
        counts[split][label] += 1
    for split, c in counts.items():
        n = c["cracked"] + c["uncracked"]
        print(f"  {split:5s} {n:6d}  cracked={c['cracked']:5d}  uncracked={c['uncracked']:6d}  "
              f"crack_ratio={c['cracked'] / max(n, 1):.3f}")


if __name__ == "__main__":
    main()
