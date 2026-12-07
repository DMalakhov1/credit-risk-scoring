"""Frozen-policy and pre-OOT provenance boundary checks."""

import json

import pytest

from credit_risk import oot_validation
from credit_risk.oot_validation import (
    _checkpoint,
    apply_frozen_policy,
    pareto_comparison,
    verify_frozen_inputs,
)


def test_frozen_cutoff_is_inclusive_and_keeps_ties():
    result = apply_frozen_policy(
        [0, 1, 0, 1],
        [0.01, 0.01, 0.1, 0.8],
        cutoff=0.01,
        lgd=0.5,
        margin=0.1,
        costs=0.01,
        appetite=0.02,
    )
    assert result["approved"] == 2
    assert result["cutoff"] == 0.01
    assert result["expected_loss"] == pytest.approx(0.01)
    assert result["expected_profit"] == pytest.approx(0.168)
    assert result["conditional_realized_outcome"] == pytest.approx(-0.42)
    assert result["risk_appetite_met"]


def test_zero_approval_and_appetite_failure_are_explicit():
    none = apply_frozen_policy(
        [0, 1],
        [0.2, 0.9],
        cutoff=None,
        lgd=0.5,
        margin=0.1,
        costs=0.01,
        appetite=0.02,
    )
    assert none["approved"] == 0
    assert none["observed_approved_br"] is None
    assert none["expected_approved_br"] is None
    assert not none["risk_appetite_met"]
    exposed = apply_frozen_policy(
        [0, 1],
        [0.2, 0.9],
        cutoff=0.2,
        lgd=0.5,
        margin=0.1,
        costs=0.01,
        appetite=0.02,
    )
    assert exposed["approved"] == 1
    assert not exposed["risk_appetite_met"]


def test_pareto_reports_tradeoffs_without_champion():
    directions = {"gini": "higher", "log_loss": "lower"}
    axes = {
        "M04": {"gini": 0.4, "log_loss": 0.1},
        "M05": {"gini": 0.5, "log_loss": 0.09},
        "M07": {"gini": 0.6, "log_loss": 0.11},
    }
    result = pareto_comparison(axes, directions)
    assert result["dominates"]["M05"] == ["M04"]
    assert result["pareto_front"] == ["M05", "M07"]
    assert result["automatic_champion"] is None


def test_tampered_freeze_stops_before_oot_and_checkpoint_hash(tmp_path):
    frozen_dir = tmp_path / "data/processed/development_freeze/a6e6aa62dc6eafd5"
    frozen_dir.mkdir(parents=True)
    (frozen_dir / "freeze_manifest.json").write_text(json.dumps({"freeze_id": "wrong"}))
    with pytest.raises(ValueError, match="freeze ID"):
        verify_frozen_inputs(tmp_path)
    assert not (tmp_path / "data/processed/feature_mart_oot.parquet").exists()
    (tmp_path / "M04.json").write_text(
        json.dumps({"complete": True, "run_hash": "a", "prediction_sha256": "bad"})
    )
    (tmp_path / "M04.predictions.parquet").write_bytes(b"not a matching prediction")
    with pytest.raises(ValueError, match="checkpoint"):
        _checkpoint(tmp_path, "M04", "a")


def test_missing_freeze_and_runner_preflight_precede_evaluation_read(
    tmp_path, monkeypatch
):
    with pytest.raises(FileNotFoundError):
        verify_frozen_inputs(tmp_path)

    def reject_freeze(root):
        raise ValueError("frozen source differs")

    monkeypatch.setattr(oot_validation, "verify_frozen_inputs", reject_freeze)
    monkeypatch.setattr(
        oot_validation.pd,
        "read_parquet",
        lambda *args, **kwargs: pytest.fail("OOT was read before freeze preflight"),
    )
    with pytest.raises(ValueError, match="frozen source"):
        oot_validation.run_oot_validation(tmp_path)
