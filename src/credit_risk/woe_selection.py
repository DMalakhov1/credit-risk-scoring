"""Conservative, deterministic Train-only selection and WoE diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def _numeric_woe(x: pd.DataFrame, names: tuple[str, ...]) -> np.ndarray:
    if not isinstance(x, pd.DataFrame) or tuple(x.columns) != names:
        raise ValueError("WoE columns or order differ")
    values = x.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("WoE must be finite")
    return values


class TrainWoESelector(TransformerMixin, BaseEstimator):
    """Remove only constants and exact duplicate Train WoE columns.

    Retain the first feature in the approved input order. IV, correlations,
    VIF, coefficient signs and temporal diagnostics remain review signals.
    """

    def __init__(self, names: tuple[str, ...]):
        self.names = names

    def fit(self, x: pd.DataFrame, y=None):
        values = _numeric_woe(x, self.names)
        if len(values) == 0:
            raise ValueError("Selection needs Train observations")
        selected = []
        excluded = {}
        for index, name in enumerate(self.names):
            column = values[:, index]
            if np.all(column == column[0]):
                excluded[name] = {"reason": "constant_train_woe"}
                continue
            duplicate = next(
                (
                    kept
                    for kept in selected
                    if np.array_equal(column, values[:, self.names.index(kept)])
                ),
                None,
            )
            if duplicate is not None:
                excluded[name] = {
                    "reason": "exact_duplicate_train_woe",
                    "retained": duplicate,
                }
            else:
                selected.append(name)
        if not selected:
            raise ValueError("Selection removed all WoE features")
        self.feature_names_in_ = np.asarray(self.names, dtype=object)
        self.n_features_in_ = len(self.names)
        self.selected_names_ = tuple(selected)
        self.excluded_ = excluded
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "selected_names_")
        _numeric_woe(x, self.names)
        return x.loc[:, self.selected_names_].copy()

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "selected_names_")
        if input_features is not None and tuple(input_features) != self.names:
            raise ValueError("WoE selector input names differ")
        return np.asarray(self.selected_names_, dtype=object)


def vif_by_feature(x: pd.DataFrame) -> dict[str, float | None]:
    """VIF from the Train Pearson matrix; singular regressions return inf."""
    names = tuple(x.columns)
    values = _numeric_woe(x, names)
    std = values.std(axis=0)
    active = np.flatnonzero(std > 0)
    result: dict[str, float | None] = {name: None for name in names}
    if len(active) < 2:
        return {name: (1.0 if std[i] > 0 else None) for i, name in enumerate(names)}
    standardized = (values[:, active] - values[:, active].mean(axis=0)) / std[active]
    correlation = standardized.T @ standardized / len(values)
    for pos, index in enumerate(active):
        others = [j for j in range(len(active)) if j != pos]
        cross = correlation[others, pos]
        multiple_r2 = float(
            cross @ np.linalg.pinv(correlation[np.ix_(others, others)]) @ cross
        )
        result[names[index]] = (
            float("inf") if multiple_r2 >= 1 - 1e-10 else 1 / (1 - multiple_r2)
        )
    return result


def train_woe_diagnostics(
    x: pd.DataFrame, weeks: pd.Series, iv: dict[str, float]
) -> dict:
    names = tuple(x.columns)
    _numeric_woe(x, names)
    if len(weeks) != len(x) or set(iv) != set(names):
        raise ValueError("Train diagnostics inputs differ")
    correlation = x.corr()
    pairs = [
        {"left": left, "right": right, "pearson_r": float(value)}
        for i, left in enumerate(names)
        for right in names[i + 1 :]
        if np.isfinite(value := correlation.loc[left, right]) and abs(value) >= 0.7
    ]
    weekly_means = x.groupby(np.asarray(weeks), sort=True).mean()
    return {
        "iv_smoothed": iv,
        "vif": {
            name: ("inf" if value == float("inf") else value)
            for name, value in vif_by_feature(x).items()
        },
        "pearson_pairs_abs_ge_0_7": pairs,
        "weekly_mean_woe_range": {
            name: float(weekly_means[name].max() - weekly_means[name].min())
            for name in names
        },
        "week_counts": {
            str(week): int(count)
            for week, count in pd.Series(np.asarray(weeks))
            .value_counts()
            .sort_index()
            .items()
        },
        "note": "Train 50-71 only; descriptive, not selection rules",
    }
