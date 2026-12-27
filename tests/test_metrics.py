import csv

import numpy as np
import pytest

from crackdet.metrics import bootstrap, load_photo_counts, metrics_at, pick_f1, pick_recall, prf_counts, sweep


def test_metrics_at():
    y = np.array([True, True, False, False])
    m = metrics_at(y, np.array([0.9, 0.4, 0.6, 0.1]), 0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1) and m["f1"] == pytest.approx(0.5)


def test_threshold_choice():
    y = np.array([True] * 4 + [False] * 4)
    s = np.array([0.95, 0.8, 0.6, 0.2, 0.7, 0.3, 0.1, 0.05])
    curve = sweep(y, s)
    t_f1 = pick_f1(curve)
    assert metrics_at(y, s, t_f1)["f1"] == max(m["f1"] for m in curve)
    t_r = pick_recall(curve, 1.0)
    assert metrics_at(y, s, t_r)["recall"] == 1.0 and t_r <= 0.2
    assert pick_recall(curve, 1.1) == pytest.approx(0.01)  # unreachable -> most permissive


def test_bootstrap_point_and_interval(tmp_path):
    p = tmp_path / "scores.csv"
    rng = np.random.default_rng(0)
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "label", "p_cracked"])
        for surf in ("deck", "wall"):
            for ph in range(8):
                for k in range(15):
                    pos = rng.random() < 0.3
                    w.writerow([f"{surf}_{ph}x-{k}.jpg", "cracked" if pos else "uncracked",
                                round(float(rng.random() * 0.6 + (0.4 if pos else 0)), 3)])
    by = load_photo_counts(str(p), 0.5)
    assert {s: len(v) for s, v in by.items()} == {"deck": 8, "wall": 8}
    point = prf_counts(sum(c.sum(axis=0) for c in by.values()))
    samples = bootstrap(by, 300, seed=0)
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
    assert np.all(lo <= point) and np.all(point <= hi)
    assert np.array_equal(samples, bootstrap(by, 300, seed=0))  # seeded


def test_load_rejects_bad_names(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("file,label,p_cracked\nnosurface.jpg,cracked,0.9\n")
    with pytest.raises(SystemExit):
        load_photo_counts(str(p), 0.5)
