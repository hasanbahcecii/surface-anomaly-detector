"""Split logic on a synthetic SDNET-like tree (no dataset needed)."""
import random
from collections import Counter

import pytest

from crackdet.data import collect, grouped_split, infer_label, infer_surface, photo_id, stratified_split


@pytest.mark.parametrize("stem,photo", [("7050-3", "7050"), ("027-1_2", "027"), ("7050", None), ("a-b", None)])
def test_photo_id(stem, photo):
    assert photo_id(stem) == photo


@pytest.mark.parametrize("rel,surface,label", [
    ("Decks/Cracked/1-1.jpg", "deck", "cracked"),
    ("Walls/Non-cracked/1-1.jpg", "wall", "uncracked"),
    ("P/UP/1-1.jpg", "pavement", "uncracked"),
    ("CD/1-1.jpg", "deck", "cracked"),            # surface from the label dir's second letter
    ("Cracked/1-1.jpg", "unknown", "cracked"),    # no surface folder
    ("misc/1-1.jpg", "unknown", None),
])
def test_infer(tmp_path, rel, surface, label):
    from pathlib import Path
    assert infer_surface(Path(rel)) == surface and infer_label(Path(rel)) == label


@pytest.fixture
def tree(tmp_path):
    rng = random.Random(0)
    for surf in ("Decks", "Pavements", "Walls"):
        for p in range(15):
            for k in range(rng.randint(5, 30)):
                lab = "Cracked" if rng.random() < 0.2 else "Non-cracked"
                d = tmp_path / surf / lab
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{surf[0]}{p:03d}-{k}.jpg").write_bytes(b"x")
    (tmp_path / "readme.txt").write_text("not an image")
    return tmp_path


def test_collect(tree):
    s = collect(tree)
    assert s and all(lab in ("cracked", "uncracked") for _, _, lab in s)
    assert {sf for _, sf, _ in s} == {"deck", "pavement", "wall"}


def test_stratified_split_is_deterministic_and_complete(tree):
    s = collect(tree)
    a, b = stratified_split(list(s), (0.7, 0.15, 0.15), 42), stratified_split(list(s), (0.7, 0.15, 0.15), 42)
    assert {k: [x[0] for x in v] for k, v in a.items()} == {k: [x[0] for x in v] for k, v in b.items()}
    assert sorted(x[0] for v in a.values() for x in v) == sorted(x[0] for x in s)
    assert abs(len(a["train"]) / len(s) - 0.7) < 0.03


def test_grouped_split_keeps_photos_together(tree):
    s = collect(tree)
    sp = grouped_split(list(s), (0.7, 0.15, 0.15), 42, trials=50)
    where = {}
    for name, items in sp.items():
        for path, surface, _ in items:
            key = (surface, photo_id(path.stem))
            assert where.setdefault(key, name) == name  # one split per photo
    assert sum(len(v) for v in sp.values()) == len(s)
    sizes = Counter({k: len(v) for k, v in sp.items()})
    assert sizes["train"] > sizes["val"] > 0 and sizes["test"] > 0


def test_grouped_split_rejects_unreadable_stems(tmp_path):
    d = tmp_path / "Walls" / "Cracked"
    d.mkdir(parents=True)
    (d / "noid.jpg").write_bytes(b"x")
    with pytest.raises(ValueError):
        grouped_split(collect(tmp_path), (0.7, 0.15, 0.15), 0, trials=1)
