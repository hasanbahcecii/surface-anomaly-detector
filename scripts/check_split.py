"""Check a split_manifest.csv for surface tags and source-photo leakage (CPU, stdlib only).

SDNET2018 patch names look like `<photo>-<patch>.jpg` (e.g. `7050-3.jpg`). If several patches of one photo land
in different splits, the test set shares photos with training and the score is optimistic. This script reads the
manifest written by prepare_data.py and reports:

  1. patches per surface tag, and which source folders end up as `unknown`
  2. how many file stems match `<photo>-<patch>`
  3. (surface group, photo) keys split across train/val/test, and how many test patches share a photo with train
  4. photos that contribute both cracked and uncracked patches (a group split must not split by label)

The surface group is the surface tag, or for `unknown` patches the source folder minus the label folder, so
untagged folders are not merged into one group.

Usage:
    python scripts/check_split.py /content/drive/MyDrive/surface-anomaly-detector/runs/baseline/split_manifest.csv
    python scripts/check_split.py data/processed/split_manifest.csv --out leakage.json
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import PurePosixPath

STEM_RE = re.compile(r"^(?P<photo>[^-]+)-\d+(?:_\d+)?$")  # same rule as prepare_data.PHOTO_RE
SPLITS = ("train", "val", "test")


def photo_id(stem: str) -> str | None:
    m = STEM_RE.match(stem)
    return m.group("photo") if m else None


def surface_group(surface: str, source: str) -> str:
    if surface != "unknown":
        return surface
    label_dir = PurePosixPath(source.replace("\\", "/")).parent
    return "unknown:" + str(label_dir.parent)  # drop the label folder so Cracked/ and Non-cracked/ share a group


def load(path: str) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    seen, unique = set(), []
    for r in rows:  # oversampled train copies share a source; count each source once
        if r["source"] not in seen:
            seen.add(r["source"])
            unique.append(r)
    return unique


def analyse(rows: list[dict]) -> dict:
    report: dict = {"patches": len(rows)}

    # 1. surface tags
    report["surface_counts"] = dict(Counter(r["surface"] for r in rows))
    unknown_dirs = Counter(str(PurePosixPath(r["source"].replace("\\", "/")).parent)
                           for r in rows if r["surface"] == "unknown")
    report["unknown_source_dirs"] = dict(unknown_dirs.most_common())

    # 2. stem pattern
    stems = [PurePosixPath(r["source"].replace("\\", "/")).stem for r in rows]
    matched = sum(photo_id(s) is not None for s in stems)
    report["stems_matching_photo_patch"] = matched
    report["stems_not_matching_examples"] = [s for s in stems if photo_id(s) is None][:10]

    # 3. leakage by (surface group, photo)
    key_splits: dict[tuple, Counter] = defaultdict(Counter)
    key_labels: dict[tuple, set] = defaultdict(set)
    for r, stem in zip(rows, stems):
        pid = photo_id(stem)
        if pid is None:
            continue
        key = (surface_group(r["surface"], r["source"]), pid)
        key_splits[key][r["split"]] += 1
        key_labels[key].add(r["label"])

    shared = {k: c for k, c in key_splits.items() if len(c) > 1}
    report["photo_keys"] = len(key_splits)
    report["patches_per_photo_median"] = sorted(sum(c.values()) for c in key_splits.values())[len(key_splits) // 2] \
        if key_splits else 0
    report["photo_keys_in_more_than_one_split"] = len(shared)
    for s in ("val", "test"):
        total = sum(c[s] for c in key_splits.values())
        leaked = sum(c[s] for c in key_splits.values() if c["train"] > 0)
        report[f"{s}_patches_sharing_photo_with_train"] = leaked
        report[f"{s}_patches_with_photo_id"] = total
    report["shared_key_examples"] = [
        {"group": k[0], "photo": k[1], **dict(c)} for k, c in list(shared.items())[:10]
    ]

    # 4. photos with both labels
    report["photo_keys_with_both_labels"] = sum(len(v) > 1 for v in key_labels.values())

    by_group = defaultdict(lambda: [0, 0])
    for k, c in key_splits.items():
        by_group[k[0]][0] += 1
        by_group[k[0]][1] += len(c) > 1
    report["per_group_keys_and_shared"] = {g: {"keys": a, "shared": b} for g, (a, b) in sorted(by_group.items())}
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("--out", help="write the full report as JSON")
    args = ap.parse_args()

    rep = analyse(load(args.manifest))
    n = rep["patches"]
    print(f"patches: {n}")
    print("surface tags:", rep["surface_counts"])
    if rep["unknown_source_dirs"]:
        print("source folders tagged unknown:")
        for d, c in rep["unknown_source_dirs"].items():
            print(f"  {c:6d}  {d}")
    print(f"stems with a photo ID: {rep['stems_matching_photo_patch']}/{n}"
          + (f"  e.g. non-matching: {rep['stems_not_matching_examples'][:5]}"
             if rep["stems_not_matching_examples"] else ""))
    print(f"photo keys: {rep['photo_keys']}  (median {rep['patches_per_photo_median']} patches each)")
    print(f"photo keys in more than one split: {rep['photo_keys_in_more_than_one_split']}")
    for s in ("val", "test"):
        a, b = rep[f"{s}_patches_sharing_photo_with_train"], rep[f"{s}_patches_with_photo_id"]
        print(f"{s} patches whose photo is also in train: {a}/{b} ({a / max(b, 1):.1%})")
    print(f"photo keys with both cracked and uncracked patches: {rep['photo_keys_with_both_labels']}")
    print("per surface group (keys / shared):")
    for g, v in rep["per_group_keys_and_shared"].items():
        print(f"  {g:30s} {v['keys']:6d} / {v['shared']}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=2)
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
