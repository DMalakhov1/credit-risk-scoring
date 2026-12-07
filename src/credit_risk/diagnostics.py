"""Read-only arithmetic diagnostics for a frozen scorecard and PD forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss, log_loss

from .calibration import calibration_line, clipped
from .scorecard import probability_from_score


def point_decomposition(
    woe: pd.DataFrame,
    names: list[str],
    coefficients: np.ndarray,
    intercept: float,
    scorecard: dict,
) -> dict[str, np.ndarray]:
    """Verify ordered WoE columns and saved per-bin points without a fit."""
    if woe.columns.tolist() != names:
        raise ValueError("Selected WoE order differs")
    if woe.empty:
        raise ValueError("Empty WoE chunk")
    coefficient = np.asarray(coefficients, dtype=float).reshape(-1)
    if len(coefficient) != len(names) or not np.isfinite(coefficient).all():
        raise ValueError("Invalid scorecard coefficients")
    factor = float(scorecard["factor"])
    offset = float(scorecard["offset"])
    base = float(scorecard["base_points"])
    values = woe.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite WoE")
    algebraic = -factor * values * coefficient
    stored = np.empty_like(algebraic)
    for column, name in enumerate(names):
        source = name.removeprefix("woe__")
        lookup = {
            float(row["woe"]): float(row["points"])
            for row in scorecard["bin_points"][source]
        }
        stored[:, column] = woe[name].map(lookup).to_numpy(dtype=float)
    if not np.isfinite(stored).all():
        raise ValueError("WoE value has no saved bin points")
    linear = offset - factor * (intercept + values @ coefficient)
    return {
        "point_sum": base + stored.sum(axis=1),
        "linear_score": linear,
        "lookup_error": np.max(np.abs(stored - algebraic), axis=1),
        "points": stored,
    }


def score_errors(
    decomposition: dict[str, np.ndarray],
    saved_raw_pd: np.ndarray,
    inferred_raw_pd: np.ndarray,
    scorecard: dict,
    saved_raw_score: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compare saved, inferred, inverse and additive continuous score views."""
    saved = np.asarray(saved_raw_pd, dtype=float)
    inferred = np.asarray(inferred_raw_pd, dtype=float)
    points = decomposition["point_sum"]
    linear = decomposition["linear_score"]
    if (
        saved.shape != points.shape
        or inferred.shape != points.shape
        or not np.isfinite(saved).all()
        or not np.isfinite(inferred).all()
        or ((saved <= 0) | (saved >= 1)).any()
        or not np.isfinite(points).all()
        or not np.isfinite(linear).all()
    ):
        raise ValueError("Invalid scorecard inputs or probabilities")
    factor = float(scorecard["factor"])
    offset = float(scorecard["offset"])
    from_saved_pd = offset - factor * logit(saved)
    inverse = probability_from_score(points, factor=factor, offset=offset)
    result = {
        "score_additivity": np.abs(points - linear),
        "score_from_saved_pd": np.abs(points - from_saved_pd),
        "pd_inverse": np.abs(inverse - saved),
        "pd_inference": np.abs(inferred - saved),
        "bin_point_lookup": decomposition["lookup_error"],
    }
    if saved_raw_score is not None:
        raw_score = np.asarray(saved_raw_score, dtype=float)
        if raw_score.shape != points.shape or not np.isfinite(raw_score).all():
            raise ValueError("Invalid saved raw score")
        result["saved_raw_score"] = np.abs(points - raw_score)
    return result


def aligned_oot_predictions(
    mart: pd.DataFrame, predictions: pd.DataFrame
) -> pd.DataFrame:
    """Align by case_id, rejecting duplicate, absent or changed target/week."""
    if mart.case_id.isna().any() or mart.case_id.duplicated().any():
        raise ValueError("Mart case_id must be unique and nonmissing")
    if predictions.case_id.isna().any() or predictions.case_id.duplicated().any():
        raise ValueError("Prediction case_id must be unique and nonmissing")
    keyed = predictions.set_index("case_id")
    if not mart.case_id.isin(keyed.index).all():
        raise ValueError("Prediction case_id missing from mart")
    aligned = keyed.loc[mart.case_id].reset_index()
    if (
        not np.array_equal(aligned.case_id.to_numpy(), mart.case_id.to_numpy())
        or not np.array_equal(aligned.WEEK_NUM.to_numpy(), mart.WEEK_NUM.to_numpy())
        or not np.array_equal(aligned.target.to_numpy(), mart.target.to_numpy())
    ):
        raise ValueError("Prediction key, week or target differs")
    return aligned


def _validated_calibration_arrays(y, p, eps: float) -> tuple[np.ndarray, np.ndarray]:
    if not 0 < eps < 0.01:
        raise ValueError("Invalid clipping epsilon")
    try:
        labels = np.asarray(y, dtype=float)
        probability = np.asarray(p, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("Nonnumeric calibration data") from error
    if (
        labels.ndim != 1
        or probability.ndim != 1
        or len(labels) != len(probability)
        or len(labels) == 0
        or not np.isfinite(labels).all()
        or not np.isin(labels, [0, 1]).all()
        or len(np.unique(labels)) != 2
    ):
        raise ValueError("Calibration diagnostic requires both binary classes")
    return labels.astype(int), clipped(probability, eps)


def fixed_slope_intercept(y, p, *, eps: float) -> float:
    """Solve sum(sigmoid(alpha + logit(p)) - y) = 0 with slope fixed at 1."""
    labels, probability = _validated_calibration_arrays(y, p, eps)
    logits = logit(probability)

    def residual(alpha: float) -> float:
        return float(np.mean(expit(logits + alpha) - labels))

    alpha = float(brentq(residual, -50.0, 50.0, xtol=1e-12))
    if abs(residual(alpha)) > 1e-12:
        raise ValueError("Fixed-slope diagnostic did not converge")
    return alpha


def free_calibration_line(y, p, *, eps: float) -> dict[str, float]:
    """Use the historical free-slope implementation after identifiability checks."""
    labels, probability = _validated_calibration_arrays(y, p, eps)
    logits = logit(probability)
    if np.ptp(logits) <= 1e-12:
        raise ValueError("Free slope is not identifiable for constant PD")
    bad = logits[labels == 1]
    good = logits[labels == 0]
    if bad.min() > good.max() or good.min() > bad.max():
        raise ValueError("Free slope has no finite MLE under separation")
    result = calibration_line(labels, probability, eps)
    if not np.isfinite([result["intercept"], result["slope"]]).all():
        raise ValueError("Nonfinite free calibration line")
    return result


def calibration_summary(y, p, *, eps: float) -> dict[str, float | int]:
    labels, probability = _validated_calibration_arrays(y, p, eps)
    free = free_calibration_line(labels, probability, eps=eps)
    return {
        "rows": len(labels),
        "bad": int(labels.sum()),
        "observed_br": float(labels.mean()),
        "mean_pd": float(probability.mean()),
        "observed_over_expected": float(labels.sum() / probability.sum()),
        "brier": float(brier_score_loss(labels, probability)),
        "log_loss": float(log_loss(labels, probability)),
        "fixed_slope_alpha": fixed_slope_intercept(labels, probability, eps=eps),
        "free_intercept": free["intercept"],
        "free_slope": free["slope"],
    }
