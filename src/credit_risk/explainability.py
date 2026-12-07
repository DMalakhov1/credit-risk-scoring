"""Read-only additive explanations of frozen research models (log-odds scale)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit


def checked_additivity(
    contributions: np.ndarray,
    baseline: np.ndarray,
    margin: np.ndarray,
    raw_pd: np.ndarray,
    *,
    margin_tolerance: float,
    pd_tolerance: float,
) -> dict[str, float]:
    """Reject incorrect shape, scale or additivity before exporting results."""
    values = np.asarray(contributions, dtype=float)
    base = np.asarray(baseline, dtype=float).reshape(-1)
    expected_margin = np.asarray(margin, dtype=float).reshape(-1)
    expected_pd = np.asarray(raw_pd, dtype=float).reshape(-1)
    if (
        values.ndim != 2
        or values.shape[0] == 0
        or values.shape[0] != len(base)
        or len(base) != len(expected_margin)
        or len(base) != len(expected_pd)
        or not all(
            np.isfinite(v).all() for v in (values, base, expected_margin, expected_pd)
        )
        or np.any((expected_pd < 0) | (expected_pd > 1))
    ):
        raise ValueError("Invalid additive explanation arrays")
    reconstructed = base + values.sum(axis=1)
    margin_error = float(np.max(np.abs(reconstructed - expected_margin)))
    pd_error = float(np.max(np.abs(expit(reconstructed) - expected_pd)))
    if margin_error > margin_tolerance or pd_error > pd_tolerance:
        raise ValueError("Explanation additivity or raw-PD scale differs")
    return {"margin_max_abs_error": margin_error, "raw_pd_max_abs_error": pd_error}


def explain_frozen(model_id: str, model, x: pd.DataFrame, output_names: list[str]):
    """Return contributions, baseline and independent raw margin in saved order."""
    if model_id == "M04":
        transformed = model[:-1].transform(x)
        if transformed.columns.tolist() != output_names:
            raise ValueError("M04 WoE feature order differs")
        classifier = model.named_steps["classifier"]
        values = transformed.to_numpy(dtype=float) * classifier.coef_[0]
        baseline = np.full(len(x), classifier.intercept_[0], dtype=float)
        margin = classifier.decision_function(transformed)
        return values, baseline, margin, transformed
    if x.columns.tolist() != model.feature_names or output_names != model.feature_names:
        raise ValueError("Native feature order differs")
    numeric = model._numeric(x)
    if model_id == "M05":
        from catboost import Pool

        values = model.model.get_feature_importance(
            data=Pool(numeric, feature_names=output_names),
            type="ShapValues",
            thread_count=2,
        )
        margin = model.model.predict(numeric, prediction_type="RawFormulaVal")
    elif model_id == "M07":
        import xgboost as xgb

        matrix = xgb.DMatrix(numeric, feature_names=output_names)
        booster = model.model.get_booster()
        iteration_range = (0, model.model.best_iteration + 1)
        values = booster.predict(
            matrix, pred_contribs=True, iteration_range=iteration_range
        )
        margin = booster.predict(
            matrix, output_margin=True, iteration_range=iteration_range
        )
    else:
        raise ValueError("Only frozen M04, M05 and M07 are supported")
    if values.shape != (len(x), len(output_names) + 1):
        raise ValueError("Native SHAP shape differs")
    return values[:, :-1], values[:, -1], margin, numeric


def global_importance(values: np.ndarray, names: list[str]) -> pd.DataFrame:
    if (
        values.ndim != 2
        or values.shape[1] != len(names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Explanation feature names differ")
    return pd.DataFrame(
        {
            "feature": names,
            "mean_absolute_log_odds_contribution": np.mean(np.abs(values), axis=0),
        }
    ).sort_values("mean_absolute_log_odds_contribution", ascending=False, kind="stable")
