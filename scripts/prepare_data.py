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
ratio is kept. It also tags the Kaggle mirror's top-level Cracked/ and Non-cracked/ folders as `deck` (13,620
patches, the SDNET2018 deck count); the random mode keeps the old `unknown` tag so old splits reproduce exactly.
The script asserts that no (surface, photo) key is in two splits. --oversample-cracked K writes each
cracked *train* image K times (val/test untouched) to counter the ~15% crack ratio;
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
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

CRACKED_DIRS = {"cd", "cp", "cw", "cracked", "positive"}
UNCRACKED_DIRS = {"ud", "up", "uw", "non-cracked", "noncracked", "uncracked", "negative"}

SURFACE_ALIASES = {
    "d": "deck", "decks": "deck", "deck": "deck",
    "p": "pavement", "pavements": "pavement", "pavement": "pavement",
    "w": "wall", "walls": "wall", "wall": "wall",
}


# `7050-3` -> photo 7050; `027-1_2` (50 files in the Kaggle mirror) -> photo 027.
PHOTO_RE = re.compile(r"^(?P<photo>[^-]+)-\d+(?:_\d+)?$")


def photo_id(stem: str) -> str | None:
    m = PHOTO_RE.match(stem)
    return m.group("photo") if m else None


def infer_label(path: Path) -> str | None:
    for part in reversed(path.parent.parts):
        key = part.lower()
        if key in CRACKED_DIRS:
            return "cracked"
        if key in UNCRACKED_DIRS:
            return "uncracked"
    return None


def infer_surface(path: Path, root_label_is_deck: bool = False) -> str:
    """path is relative to --src. root_label_is_deck: a label dir directly under --src means deck."""
    for part in reversed(path.parent.parts):
        surface = SURFACE_ALIASES.get(part.lower())
        if surface:
            return surface
    # Fall back to the label dir's first letter's sibling: CD -> D, UP -> P, ...
    label_dir = path.parent.name.lower()
    if len(label_dir) == 2 and label_dir[1] in "dpw":
        return SURFACE_ALIASES[label_dir[1]]
    if root_label_is_deck and len(path.parts) == 2 and infer_label(path) is not None:
        return "deck"
    return "unknown"


def collect(src: Path, root_label_is_deck: bool = False) -> list[tuple[Path, str, str]]:
    samples, skipped = [], 0
    for path in sorted(src.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        label = infer_label(path.relative_to(src))
        if label is None:
            skipped += 1
            continue
        samples.append((path, infer_surface(path.relative_to(src), root_label_is_deck), label))
    if skipped:
        print(f"[warn] skipped {skipped} images with no recognizable label dir", file=sys.stderr)
    return samples


def stratified_split(samples, ratios, seed):
    groups = defaultdict(list)
    for s in samples:
        groups[(s[1], s[2])].append(s)

    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for key in sorted(groups):
        items = groups[key]
        rng.shuffle(items)
        n_train = round(len(items) * ratios[0])
        n_val = round(len(items) * ratios[1])
        splits["train"] += items[:n_train]
        splits["val"] += items[n_train:n_train + n_val]
        splits["test"] += items[n_train + n_val:]
    return splits


def grouped_split(samples, ratios, seed, trials):
    """Assign whole (surface, photo) groups to splits, per surface. Returns the same dict as stratified_split."""
    by_surface = defaultdict(lambda: defaultdict(list))
    for s in samples:
        pid = photo_id(s[0].stem)
        if pid is None:
            sys.exit(f"cannot read a photo ID from {s[0].name}; extend PHOTO_RE")
        by_surface[s[1]][pid].append(s)

    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    names = list(splits)
    for surface in sorted(by_surface):
        photos = by_surface[surface]
        ids = sorted(photos)
        n = sum(len(v) for v in photos.values())
        counts = {pid: (len(v), sum(x[2] == "cracked" for x in v)) for pid, v in photos.items()}
        crack = sum(c for _, c in counts.values()) / n
        best = None
        for _ in range(trials):
            rng.shuffle(ids)
            assign, filled, k = {}, [0, 0, 0], 0
            for pid in ids:  # fill train, then val, then test, by patch count
                while k < 2 and filled[k] >= ratios[k] * n:
                    k += 1
                assign[pid] = k
                filled[k] += len(photos[pid])
            size, cracked = [0, 0, 0], [0, 0, 0]
            for pid, j in assign.items():
                size[j] += counts[pid][0]
                cracked[j] += counts[pid][1]
            cost = sum(abs(size[j] / n - ratios[j]) + abs(cracked[j] / size[j] - crack) if size[j] else 10
                       for j in range(3))
            if best is None or cost < best[0]:
                best = (cost, dict(assign))
        for pid, j in sorted(best[1].items()):
            splits[names[j]] += photos[pid]

    keys = {name: {(x[1], photo_id(x[0].stem)) for x in items} for name, items in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = keys[a] & keys[b]
        assert not overlap, f"photo keys in both {a} and {b}: {sorted(overlap)[:5]}"
    for name in names:
        print(f"  {name:5s} photos per surface: "
              + ", ".join(f"{sf}={sum(k[0] == sf for k in keys[name])}" for sf in sorted(by_surface)))
    return splits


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

    samples = collect(args.src, root_label_is_deck=args.group_by_source)
    if not samples:
        sys.exit(f"no labeled images found under {args.src}")

    if args.out.exists():
        shutil.rmtree(args.out)

    if args.group_by_source:
        unknown = sum(s[1] == "unknown" for s in samples)
        if unknown:
            sys.exit(f"{unknown} images have no surface tag; fix infer_surface before a grouped split")
        splits = grouped_split(samples, args.ratios, args.seed, args.group_trials)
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
                manifest_rows.append((split, label, surface, str(path.relative_to(args.src)), str(dst.relative_to(args.out))))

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
        print(f"  {split:5s} {n:6d}  cracked={c['cracked']:5d}  uncracked={c['uncracked']:6d}  crack_ratio={c['cracked'] / max(n, 1):.3f}")


if __name__ == "__main__":
    main()
