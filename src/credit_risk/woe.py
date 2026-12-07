"""Transparent binary WoE/IV arithmetic for fixed numeric bins."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd


def numeric_bin_labels(
    values: Sequence[float] | pd.Series | np.ndarray,
    splits: Sequence[float],
    *,
    special_values: Sequence[float] = (),
) -> np.ndarray:
    """Assign observed values to right-open bins; keep NULL and special separate."""
    x = pd.Series(values).to_numpy(dtype=float, na_value=np.nan)
    edges = np.asarray(splits, dtype=float)
    if (
        not np.isfinite(edges).all()
        or np.any(np.diff(edges) <= 0)
        or not np.isfinite(special_values).all()
        or np.isinf(x).any()
    ):
        raise ValueError("Bin boundaries, special codes and values must be finite")
    labels = np.empty(len(x), dtype=object)
    missing = np.isnan(x)
    labels[missing] = "missing"
    special = np.zeros(len(x), dtype=bool)
    for value in special_values:
        mask = ~missing & (x == value)
        labels[mask] = f"special_{value:g}"
        special |= mask
    regular = ~missing & ~special
    indices = np.searchsorted(edges, x[regular], side="right")
    labels[regular] = [f"bin_{index}" for index in indices]
    return labels


def woe_iv_table(
    labels: Sequence[str] | np.ndarray,
    target: Sequence[int] | np.ndarray,
    *,
    alpha: float = 0.5,
    bin_order: Sequence[str] | None = None,
) -> tuple[list[dict], float]:
    """WoE=ln(Good share/Bad share), IV=sum((Good-Bad share)*WoE).

    Add alpha to each class count in every *observed* bin, then renormalize
    by class total + alpha * number of observed bins. Empty configured bins
    remain neutral (WoE=IV=0) for unseen missing or special values. With
    alpha=0, zero-class observed bins are rejected instead of yielding infinity.
    """
    y = np.asarray(target)
    groups = pd.Series(labels, dtype="object").fillna("missing").astype(str)
    if (
        len(groups) == 0
        or len(groups) != len(y)
        or not np.isin(y, [0, 1]).all()
        or len(np.unique(y)) != 2
        or not math.isfinite(alpha)
        or alpha < 0
    ):
        raise ValueError("WoE needs aligned bins, both target classes and alpha >= 0")
    observed = groups.unique().tolist()
    order = observed if bin_order is None else list(bin_order)
    if len(order) != len(set(order)) or not set(observed).issubset(order):
        raise ValueError("Bin order must uniquely include all observed bins")
    good_total = int((y == 0).sum())
    bad_total = int((y == 1).sum())
    n_observed = len(observed)
    good_denom = good_total + alpha * n_observed
    bad_denom = bad_total + alpha * n_observed
    rows = []
    total_iv = 0.0
    for name in order:
        mask = groups.eq(name).to_numpy()
        good = int(((y == 0) & mask).sum())
        bad = int(((y == 1) & mask).sum())
        count = good + bad
        if count:
            if alpha == 0 and (good == 0 or bad == 0):
                raise ValueError("Zero-class bin requires positive smoothing")
            good_share = (good + alpha) / good_denom
            bad_share = (bad + alpha) / bad_denom
            woe = math.log(good_share / bad_share)
            contribution = (good_share - bad_share) * woe
            total_iv += contribution
        else:
            good_share = bad_share = contribution = woe = 0.0
        rows.append(
            {
                "bin": name,
                "count": count,
                "good": good,
                "bad": bad,
                "good_distribution": good_share,
                "bad_distribution": bad_share,
                "bad_rate": bad / count if count else None,
                "woe": woe,
                "iv_contribution": contribution,
                "zero_class_smoothed": bool(count and (good == 0 or bad == 0)),
            }
        )
    return rows, total_iv
