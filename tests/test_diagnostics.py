"""Synthetic scorecard and calibration diagnostic invariants."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from credit_risk.diagnostics import (
    aligned_oot_predictions,
    calibration_summary,
    fixed_slope_intercept,
    free_calibration_line,
    point_decomposition,
    score_errors,
)
from credit_risk.scorecard import probability_from_score, score_scale


def _synthetic_scorecard():
    factor, offset = score_scale()
    names = ["woe__regular", "woe__special"]
    coefficients = np.array([-0.7, 0.3])
    intercept = -2.0
    bins = {
        "regular": [
            {"woe": value, "points": -factor * coefficients[0] * value}
            for value in (-0.5, 0.0, 0.8)
        ],
        "special": [
            {"woe": value, "points": -factor * coefficients[1] * value}
            for value in (-0.2, 0.0, 0.4)
        ],
    }
    card = {
        "factor": factor,
        "offset": offset,
        "base_points": offset - factor * intercept,
        "bin_points": bins,
    }
    return names, coefficients, intercept, card


def test_pdo_inverse_and_chunked_regular_missing_special_points():
    names, coefficients, intercept, card = _synthetic_scorecard()
    factor, offset = card["factor"], card["offset"]
    assert offset + factor * math.log(40) - (
        offset + factor * math.log(20)
    ) == pytest.approx(50)
    assert (
        np.diff(
            probability_from_score([550, 600, 650], factor=factor, offset=offset)
        ).max()
        < 0
    )
    woe = pd.DataFrame(
        {
            names[0]: [-0.5, 0.0, 0.8, -0.5, 0.0, 0.8],
            names[1]: [0.4, 0.0, -0.2, 0.4, 0.0, -0.2],
        }
    )
    expected = expit(intercept + woe.to_numpy() @ coefficients)
    observed = 0
    for start in range(0, len(woe), 2):
        chunk = woe.iloc[start : start + 2]
        raw = expected[start : start + 2]
        part = point_decomposition(chunk, names, coefficients, intercept, card)
        errors = score_errors(part, raw, raw, card)
        assert all(float(np.max(value)) < 1e-12 for value in errors.values())
        np.testing.assert_allclose(
            part["point_sum"],
            card["base_points"] + part["points"].sum(axis=1),
            rtol=0,
            atol=1e-12,
        )
        observed += len(chunk)
    assert observed == len(woe)
    with pytest.raises(ValueError, match="order"):
        point_decomposition(woe[names[::-1]], names, coefficients, intercept, card)
    with pytest.raises(ValueError, match="no saved bin"):
        point_decomposition(
            woe.assign(**{names[0]: 99}), names, coefficients, intercept, card
        )


def test_score_errors_detect_saved_pd_and_score_tampering():
    names, coefficients, intercept, card = _synthetic_scorecard()
    woe = pd.DataFrame({names[0]: [0.0, 0.8], names[1]: [0.0, 0.4]})
    part = point_decomposition(woe, names, coefficients, intercept, card)
    raw = expit(intercept + woe.to_numpy() @ coefficients)
    errors = score_errors(part, raw, raw + 0.01, card, part["point_sum"] + 1)
    assert errors["pd_inference"].max() == pytest.approx(0.01)
    assert errors["saved_raw_score"].max() == pytest.approx(1)
    with pytest.raises(ValueError, match="probabilities"):
        score_errors(part, np.array([0.0, 1.0]), raw, card)


def test_case_id_alignment_rejects_missing_duplicate_and_target_change():
    mart = pd.DataFrame({"case_id": [2, 1], "WEEK_NUM": [86, 87], "target": [0, 1]})
    pred = pd.DataFrame(
        {
            "case_id": [1, 2],
            "WEEK_NUM": [87, 86],
            "target": [1, 0],
            "raw_pd": [0.2, 0.1],
        }
    )
    assert aligned_oot_predictions(mart, pred).raw_pd.tolist() == [0.1, 0.2]
    with pytest.raises(ValueError, match="duplicate|unique"):
        aligned_oot_predictions(mart, pred.assign(case_id=[1, 1]))
    with pytest.raises(ValueError, match="missing"):
        aligned_oot_predictions(mart, pred.assign(case_id=[1, 3]))
    with pytest.raises(ValueError, match="target differs"):
        aligned_oot_predictions(mart, pred.assign(target=[0, 0]))


def test_fixed_slope_bias_direction_and_residual():
    y = np.array([0] * 50 + [1] * 50)
    positive = fixed_slope_intercept(y, np.full(100, 0.1), eps=1e-6)
    negative = fixed_slope_intercept(y, np.full(100, 0.9), eps=1e-6)
    assert positive == pytest.approx(logit(0.5) - logit(0.1), abs=1e-10)
    assert negative == pytest.approx(logit(0.5) - logit(0.9), abs=1e-10)
    assert positive > 0 > negative
    assert fixed_slope_intercept(y, np.linspace(0, 1, 100), eps=1e-6) == pytest.approx(
        0, abs=1e-10
    )


def test_free_line_and_degenerate_samples():
    p = np.tile([0.1, 0.2, 0.4, 0.7], 100)
    rng = np.random.default_rng(42)
    y = rng.binomial(1, expit(-0.2 + 0.7 * logit(p)))
    summary = calibration_summary(y, p, eps=1e-6)
    direct = free_calibration_line(y, p, eps=1e-6)
    assert summary["free_intercept"] == pytest.approx(direct["intercept"])
    assert summary["free_slope"] == pytest.approx(direct["slope"])
    assert summary["free_intercept"] == pytest.approx(-0.2, abs=0.15)
    assert summary["free_slope"] == pytest.approx(0.7, abs=0.15)
    assert 0 < summary["mean_pd"] < 1
    assert 0 < summary["brier"] < 1
    with pytest.raises(ValueError, match="constant PD"):
        free_calibration_line([0, 1], [0.5, 0.5], eps=1e-6)
    for labels, probability in (
        ([], []),
        ([0, 0], [0.1, 0.2]),
        ([0, 1], [np.nan, 0.2]),
        ([0, 1], ["bad", 0.2]),
        ([0, 1], [0.2, 2.0]),
    ):
        with pytest.raises(ValueError):
            fixed_slope_intercept(labels, probability, eps=1e-6)
    with pytest.raises(ValueError, match="separation"):
        free_calibration_line([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], eps=1e-6)
