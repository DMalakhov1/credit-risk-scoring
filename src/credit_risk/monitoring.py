"""Frozen Train-reference retrospective drift and weekly backtesting."""

from __future__ import annotations

import numpy as np

from .baselines import binary_smoke_metrics


def bin_counts(values, reference: dict) -> list[int]:
    sample = np.asarray(values, dtype=float)
    missing = np.isnan(sample)
    special_value = reference["special_value"]
    special = (
        (sample == special_value) & ~missing
        if special_value is not None
        else np.zeros(len(sample), bool)
    )
    numeric = ~(missing | special)
    if not np.isfinite(sample[numeric]).all():
        raise ValueError("Monitoring values must be finite or missing")
    numeric_bins = np.searchsorted(reference["cuts"], sample[numeric], side="right")
    counts = [int(missing.sum())]
    if special_value is not None:
        counts.append(int(special.sum()))
    counts.extend(
        np.bincount(numeric_bins, minlength=len(reference["cuts"]) + 1).tolist()
    )
    return counts


def train_reference(
    values, *, quantiles: int = 10, special_value: float | None = None
) -> dict:
    if quantiles < 2:
        raise ValueError("At least two quantiles are required")
    sample = np.asarray(values, dtype=float)
    numeric = sample[~np.isnan(sample)]
    if special_value is not None:
        numeric = numeric[numeric != special_value]
    if not np.isfinite(numeric).all():
        raise ValueError("Train reference has nonfinite numeric values")
    if len(numeric):
        cutpoints = np.unique(
            np.quantile(numeric, np.arange(1, quantiles) / quantiles, method="nearest")
        )
        cuts = cutpoints[
            (cutpoints > numeric.min()) & (cutpoints < numeric.max())
        ].tolist()
    else:
        cuts = []
    reference = {
        "cuts": cuts,
        "special_value": special_value,
        "train_rows": len(sample),
    }
    reference["train_counts"] = bin_counts(sample, reference)
    return reference


def population_stability(
    reference_counts, current_counts, *, smoothing: float = 0.5
) -> float:
    reference = np.asarray(reference_counts, dtype=float)
    current = np.asarray(current_counts, dtype=float)
    if (
        reference.shape != current.shape
        or reference.ndim != 1
        or not len(reference)
        or (reference < 0).any()
        or (current < 0).any()
        or reference.sum() <= 0
        or current.sum() <= 0
        or smoothing <= 0
    ):
        raise ValueError("PSI/CSI need compatible nonempty nonnegative counts")
    ref_share = (reference + smoothing) / (reference.sum() + smoothing * len(reference))
    cur_share = (current + smoothing) / (current.sum() + smoothing * len(current))
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def drift(
    reference: dict, values, *, smoothing: float, amber: float, red: float
) -> dict:
    if not 0 <= amber < red:
        raise ValueError("Drift thresholds must increase")
    counts = bin_counts(values, reference)
    value = population_stability(reference["train_counts"], counts, smoothing=smoothing)
    return {
        "value": value,
        "status": "Green" if value < amber else "Amber" if value < red else "Red",
        "counts": counts,
        "missing_rate": counts[0] / sum(counts),
    }


def weekly_backtest(y, pd_bad) -> dict:
    labels = np.asarray(y)
    probabilities = np.asarray(pd_bad)
    if len(np.unique(labels)) < 2:
        return {
            "observed_br": float(labels.mean()),
            "mean_pd": float(probabilities.mean()),
            "gini": None,
            "ks": None,
            "brier": float(np.mean((labels - probabilities) ** 2)),
            "observed_over_expected": float(labels.sum() / probabilities.sum())
            if probabilities.sum()
            else None,
        }
    metrics = binary_smoke_metrics(labels, probabilities)
    return {
        "observed_br": metrics["bad_rate"],
        "mean_pd": metrics["mean_pd"],
        "observed_over_expected": metrics["observed_over_expected"],
        "gini": metrics["gini"],
        "ks": metrics["ks"],
        "brier": metrics["brier"],
    }
