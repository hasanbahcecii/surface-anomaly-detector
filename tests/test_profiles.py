import json

import pytest

pytest.importorskip("cv2")

from crackdet.detector import profile_threshold  # noqa: E402


def test_profiles(tmp_path):
    run = tmp_path / "runs" / "x"
    (run / "weights").mkdir(parents=True)
    weights = run / "weights" / "best.onnx"
    assert profile_threshold(weights, "default") == 0.5
    with pytest.raises(FileNotFoundError):
        profile_threshold(weights, "sensitive")
    (run / "threshold.json").write_text(json.dumps({"threshold": 0.07}))
    assert profile_threshold(weights, "sensitive") == pytest.approx(0.07)
    other = tmp_path / "t.json"
    other.write_text(json.dumps({"threshold": 0.2}))
    assert profile_threshold(weights, "sensitive", other) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        profile_threshold(weights, "fast")
