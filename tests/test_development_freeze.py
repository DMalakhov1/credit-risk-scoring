"""Synthetic boundary checks for development diagnostics and policy freeze."""

import numpy as np
import pytest

from credit_risk import development_freeze
from credit_risk.credit_policy import (
    choose_policy,
    common_attainable_counts,
    evaluate_policy,
    fractional_volume_diagnostic,
    policy_frontier,
)
from credit_risk.development_freeze import freeze_digest
from credit_risk.development_validation import cap_deciles, paired_bootstrap_gini
from credit_risk.monitoring import (
    drift,
    population_stability,
    train_reference,
    weekly_backtest,
)


def test_paired_bootstrap_uses_same_rows_and_is_deterministic():
    y = np.array([0, 0, 1, 0, 1, 0, 1, 0, 1, 0] * 5)
    predictions = {
        "a": np.where(y, 0.8, 0.2),
        "b": np.where(y, 0.6, 0.4),
        "c": np.full(len(y), 0.5),
    }
    first = paired_bootstrap_gini(y, predictions, repeats=20, seed=42)
    assert first == paired_bootstrap_gini(y, predictions, repeats=20, seed=42)
    assert first["a_minus_c"]["difference"] == pytest.approx(1.0)
    assert first["a_minus_b"]["difference"] == pytest.approx(0.0)


def test_cap_and_deciles_keep_ties_together():
    result = cap_deciles([0, 1, 0, 1], [0.2, 0.2, 0.8, 0.8])
    assert sum(row["count"] for row in result["deciles"]) == 4
    assert all(row["count"] == 2 for row in result["deciles"])
    assert len(cap_deciles([0, 1], [0.5, 0.5])["deciles"]) == 1


def test_psi_csi_missing_special_constant_and_zero_frequency():
    ref = train_reference([np.nan, -1, 1, 1, 1, 2], special_value=-1)
    assert ref["train_counts"][:2] == [1, 1]
    assert ref["cuts"] == []  # repeated quantiles collapse
    report = drift(ref, [np.nan, -1, -1, 2], smoothing=0.5, amber=0.1, red=0.25)
    assert sum(report["counts"]) == 4
    assert report["missing_rate"] == 0.25
    assert np.isfinite(report["value"])
    assert population_stability([10, 0], [0, 10]) > 0
    with pytest.raises(ValueError):
        population_stability([1], [1, 2])


def test_policy_cutoff_ties_zero_approval_and_unit_economics():
    y = [0, 1, 0, 1]
    p = [0.01, 0.01, 0.1, 0.8]
    frontier = policy_frontier(y, p)
    assert frontier["approved"].tolist() == [2, 3, 4]
    with pytest.raises(ValueError):
        evaluate_policy(frontier, 1, lgd=0.5, margin=0.1, costs=0.01, total=4)
    two = evaluate_policy(frontier, 2, lgd=0.5, margin=0.1, costs=0.01, total=4)
    assert two["cutoff"] == 0.01
    assert two["expected_loss"] == pytest.approx(0.01)
    assert two["expected_profit"] == pytest.approx(0.168)
    assert two["conditional_realized_outcome"] == pytest.approx(-0.42)
    none = choose_policy(y, p, lgd=0.7, margin=0.05, costs=0.1, appetite=0.001)
    assert none["approved"] == 0
    assert none["observed_approved_br"] is None
    assert none["expected_approved_br"] is None
    assert none["expected_profit"] == 0


def test_equal_volume_requires_common_whole_tie_count_and_freeze_digest():
    a = policy_frontier([0, 1, 0, 1], [0.1, 0.1, 0.2, 0.3])
    b = policy_frontier([0, 1, 0, 1], [0.1, 0.1, 0.1, 0.1])
    assert common_attainable_counts({"a": a, "b": b}, 4, [0.5]) == []
    fractional = fractional_volume_diagnostic(
        [0, 1, 0, 1],
        [0.1, 0.1, 0.1, 0.1],
        2,
        lgd=0.5,
        margin=0.1,
        costs=0.01,
    )
    assert fractional["approved"] == 2
    assert fractional["boundary_tie_fraction"] == 0.5
    assert fractional["executable_cutoff"] is False
    assert fractional["observed_approved_br"] == 0.5
    manifest = {"run_hash": "x", "artifact_sha256": {"a": "hash"}}
    manifest["freeze_id"] = freeze_digest(manifest)
    assert freeze_digest(manifest) == manifest["freeze_id"]
    manifest["artifact_sha256"]["a"] = "tampered"
    assert freeze_digest(manifest) != manifest["freeze_id"]


def test_single_class_week_and_invalid_policy_probability() -> None:
    result = weekly_backtest([0, 0], [0.0, 0.0])
    assert result["gini"] is None and result["ks"] is None
    assert result["observed_over_expected"] is None
    with pytest.raises(ValueError, match="finite PD"):
        policy_frontier([0, 1], [0.2, np.nan])
    with pytest.raises(ValueError, match="finite PD"):
        policy_frontier([0, 1], [0.2, 1.01])


def test_development_runner_resource_preflight_precedes_artifact_reads(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        development_freeze.psutil,
        "virtual_memory",
        lambda: type("RAM", (), {"available": 3 * 2**30})(),
    )
    monkeypatch.setattr(
        development_freeze.yaml,
        "safe_load",
        lambda *args: pytest.fail("Config read before RAM preflight"),
    )
    with pytest.raises(RuntimeError, match="below 4 GiB"):
        development_freeze.run_development_freeze(tmp_path)
