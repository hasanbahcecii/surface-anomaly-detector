"""SDNET2018 file discovery and train/val/test splits (used by scripts/prepare_data.py).

A sample is `(path, surface, label)`: surface in {deck, pavement, wall, unknown}, label in {cracked, uncracked}.
Patch file stems are `<photo>-<patch>`; `photo_id` reads the source photo, which `grouped_split` keeps in one split.
"""

from __future__ import annotations

import random
import re
import sys
from collections import defaultdict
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


def infer_surface(path: Path) -> str:
    for part in reversed(path.parent.parts):
        surface = SURFACE_ALIASES.get(part.lower())
        if surface:
            return surface
    # Fall back to the label dir's first letter's sibling: CD -> D, UP -> P, ...
    label_dir = path.parent.name.lower()
    if len(label_dir) == 2 and label_dir[1] in "dpw":
        return SURFACE_ALIASES[label_dir[1]]
    return "unknown"


def collect(src: Path) -> list[tuple[Path, str, str]]:
    samples, skipped = [], 0
    for path in sorted(src.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        label = infer_label(path.relative_to(src))
        if label is None:
            skipped += 1
            continue
        samples.append((path, infer_surface(path.relative_to(src)), label))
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
            raise ValueError(f"cannot read a photo ID from {s[0].name}; extend PHOTO_RE")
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
