"""Score direction, PDO and inverse probability arithmetic."""

import json
import math

import numpy as np
import pytest

from credit_risk import scorecard
from credit_risk.scorecard import probability_from_score, score_scale


def test_score_scale_pdo_direction_and_inverse() -> None:
    factor, offset = score_scale()
    score = offset + factor * math.log(20)
    assert score == pytest.approx(600)
    assert offset + factor * math.log(40) == pytest.approx(650)
    assert probability_from_score([score], factor=factor, offset=offset)[
        0
    ] == pytest.approx(1 / 21)
    assert (
        np.diff(probability_from_score([600, 650], factor=factor, offset=offset))[0] < 0
    )


def test_invalid_scale() -> None:
    with pytest.raises(ValueError):
        score_scale(base_good_bad_odds=0)
    with pytest.raises(ValueError):
        score_scale(pdo=0)


def test_extreme_scores_preserve_finite_probability_direction() -> None:
    factor, offset = score_scale()
    values = probability_from_score([-1e6, 600, 1e6], factor=factor, offset=offset)
    assert np.isfinite(values).all()
    assert np.all(np.diff(values) < 0)
    assert values[0] == 1 and values[-1] == 0


def test_scorecard_rejects_bad_model_hash_before_unpickle(tmp_path, monkeypatch):
    directory = tmp_path / "data/processed/p3_standard" / scorecard.M04_RUN
    directory.mkdir(parents=True)
    (directory / "M04.joblib").write_bytes(b"not a verified model")
    (directory / "M04.json").write_text(
        json.dumps({"model_id": "M04", "model_sha256": "0" * 64, "run_hash": "r"})
    )
    (directory / "manifest.json").write_text(json.dumps({"run_hash": "r"}))
    monkeypatch.setattr(
        scorecard.joblib,
        "load",
        lambda *args: pytest.fail("Unverified model was deserialized"),
    )
    with pytest.raises(ValueError, match="Saved M04 identity differs"):
        scorecard.build_scorecard(tmp_path)
