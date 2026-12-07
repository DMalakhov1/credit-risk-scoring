"""Saved-prediction development diagnostics without model fitting."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def cap_deciles(y, pd_bad) -> dict:
    labels = np.asarray(y, dtype=int)
    probability = np.asarray(pd_bad, dtype=float)
    if (
        len(labels) != len(probability)
        or not len(labels)
        or not np.isin(labels, [0, 1]).all()
        or labels.sum() == 0
    ):
        raise ValueError("CAP needs aligned labels with bad cases")
    order = np.argsort(-probability, kind="stable")
    ranked_pd = probability[order]
    ranked_y = labels[order]
    first = np.r_[0, np.flatnonzero(np.diff(ranked_pd) != 0) + 1]
    group_sizes = np.diff(np.r_[first, len(labels)])
    group_bad = np.add.reduceat(ranked_y, first)
    x = np.r_[0, np.cumsum(group_sizes) / len(labels)]
    yy = np.r_[0, np.cumsum(group_bad) / labels.sum()]
    grid = np.linspace(0, 1, 101)
    cap = {
        "population_share": grid.tolist(),
        "bad_capture": np.interp(grid, x, yy).tolist(),
        "area": float(np.trapezoid(yy, x)),
    }
    # qcut drops duplicate edges, so a tied PD group is never split.
    bins = (
        np.zeros(len(probability), dtype=int)
        if len(np.unique(probability)) == 1
        else pd.qcut(probability, q=10, labels=False, duplicates="drop")
    )
    table = pd.DataFrame({"bin": bins, "pd": probability, "bad": labels})
    rows = []
    for bin_id, part in table.groupby("bin", sort=False):
        rows.append(
            {
                "bin_low_risk_first": int(bin_id),
                "count": int(len(part)),
                "bad_count": int(part.bad.sum()),
                "observed_br": float(part.bad.mean()),
                "mean_pd": float(part.pd.mean()),
                "lift": float(part.bad.mean() / labels.mean()),
            }
        )
    return {
        "cap": cap,
        "deciles": sorted(rows, key=lambda row: row["bin_low_risk_first"]),
    }


def paired_bootstrap_gini(
    y,
    probabilities: dict[str, np.ndarray],
    *,
    repeats: int = 1000,
    seed: int = 42,
    percentiles=(2.5, 97.5),
) -> dict:
    labels = np.asarray(y, dtype=int)
    if (
        repeats < 1
        or len(np.unique(labels)) != 2
        or any(len(p) != len(labels) for p in probabilities.values())
    ):
        raise ValueError("Paired bootstrap needs aligned two-class samples")
    pairs = list(combinations(probabilities, 2))
    observed = {
        f"{a}_minus_{b}": float(
            2
            * (
                roc_auc_score(labels, probabilities[a])
                - roc_auc_score(labels, probabilities[b])
            )
        )
        for a, b in pairs
    }
    draws = {name: np.empty(repeats) for name in observed}
    rng = np.random.default_rng(seed)
    for iteration in range(repeats):
        indices = rng.integers(0, len(labels), size=len(labels))
        sampled_y = labels[indices]
        if sampled_y.min() == sampled_y.max():
            raise ValueError(
                "Bootstrap draw has one class; predefined draw count cannot be met"
            )
        gini = {
            name: 2 * roc_auc_score(sampled_y, np.asarray(p)[indices]) - 1
            for name, p in probabilities.items()
        }
        for a, b in pairs:
            draws[f"{a}_minus_{b}"][iteration] = gini[a] - gini[b]
    return {
        name: {
            "difference": observed[name],
            "ci_low": float(np.percentile(draws[name], percentiles[0])),
            "ci_high": float(np.percentile(draws[name], percentiles[1])),
            "repeats": repeats,
            "seed": seed,
        }
        for name in observed
    }
