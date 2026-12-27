import json

import numpy as np
import pytest

from crackdet.cells import average_precision, cell_scores, counts, load_labels, prf


def test_cell_scores_means_and_edges():
    heat = np.zeros((300, 260), np.float32)
    heat[:128, :128] = 1.0
    heat[256:, 256:] = 0.5  # 44 x 4 edge cell
    s = cell_scores(heat, 128)
    assert s.shape == (3, 3)
    assert s[0, 0] == pytest.approx(1.0) and s[2, 2] == pytest.approx(0.5) and s[1, 1] == 0


def test_counts_and_prf():
    scores = np.array([[0.9, 0.2], [0.6, 0.1]])
    mask = np.array([[True, True], [False, False]])
    c = counts(scores, mask, 0.5)
    assert c == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert prf(c) == {"precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert prf({"tp": 0, "fp": 0, "fn": 3, "tn": 1})["precision"] is None


def test_average_precision():
    mask = np.array([True, False, True, False])
    assert average_precision(np.array([0.9, 0.1, 0.8, 0.2]), mask) == pytest.approx(1.0)
    assert average_precision(np.array([0.1, 0.9, 0.2, 0.8]), mask) == pytest.approx((1 / 3 + 2 / 4) / 2)
    assert average_precision(np.array([0.5] * 4), mask) == pytest.approx((1 / 3 + 2 / 4) / 2)  # ties pessimistic
    assert average_precision(np.zeros(3), np.zeros(3, bool)) is None


def test_load_labels(tmp_path):
    p = tmp_path / "a.cells.json"
    p.write_text(json.dumps({"image": "a.jpg", "width": 300, "height": 200, "cell": 128, "rows": 2, "cols": 3,
                             "cracked": [[0, 2], [1, 0]]}))
    m = load_labels(p)["mask"]
    assert m.shape == (2, 3) and m.sum() == 2 and m[0, 2] and m[1, 0]
    p.write_text(json.dumps({"image": "a.jpg", "width": 300, "height": 200, "cell": 128, "rows": 3, "cols": 3,
                             "cracked": []}))
    with pytest.raises(ValueError):
        load_labels(p)
