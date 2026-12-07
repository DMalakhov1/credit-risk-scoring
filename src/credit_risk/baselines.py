"""Research-only P1/P2 numeric pipelines and binary FAST smoke metrics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


def _check_numeric_frame(x: pd.DataFrame, names: tuple[str, ...]) -> None:
    if not isinstance(x, pd.DataFrame) or tuple(x.columns) != names:
        raise ValueError("Input schema or column order differs from research whitelist")
    if any(not pd.api.types.is_numeric_dtype(x[name]) for name in names):
        raise ValueError("All research predictors must be numeric")
    values = x.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError("Infinite predictor value is not permitted")


class NumericSchemaGuard(TransformerMixin, BaseEstimator):
    """Reject changed columns and nonnumeric/inf values at fit and prediction."""

    def __init__(self, names: tuple[str, ...]):
        self.names = names

    def fit(self, x: pd.DataFrame, y=None):
        _check_numeric_frame(x, self.names)
        self.feature_names_in_ = np.asarray(self.names, dtype=object)
        self.n_features_in_ = len(self.names)
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self)
        _check_numeric_frame(x, self.names)
        return x

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self)
        if input_features is not None and tuple(input_features) != self.names:
            raise ValueError("Input feature names differ")
        return np.asarray(self.names, dtype=object)


class AdvancedNumericFeatures(TransformerMixin, BaseEstimator):
    """Train-fitted missing signals and explicit unknown -1 DPD state."""

    def __init__(
        self,
        names: tuple[str, ...],
        raw_names: tuple[str, ...],
        special_names: tuple[str, ...],
        existing_missing: tuple[tuple[str, str], ...],
        existing_special: tuple[tuple[str, str], ...],
    ):
        self.names = names
        self.raw_names = raw_names
        self.special_names = special_names
        self.existing_missing = existing_missing
        self.existing_special = existing_special

    def _check_existing(self, x: pd.DataFrame) -> None:
        for source, indicator in self.existing_missing:
            flag = x[indicator]
            if flag.isna().any() or not flag.isin([0, 1]).all():
                raise ValueError(f"Invalid existing missing indicator: {indicator}")
            if not np.array_equal(x[source].isna().to_numpy(), flag.eq(1).to_numpy()):
                raise ValueError(f"Existing missing indicator differs: {indicator}")
        for source, indicator in self.existing_special:
            expected = x[source].eq(-1).where(x[source].notna())
            actual = x[indicator]
            if not actual[actual.notna()].isin([0, 1]).all() or not np.array_equal(
                expected.isna().to_numpy(), actual.isna().to_numpy()
            ):
                raise ValueError(f"Invalid existing special indicator: {indicator}")
            if not np.array_equal(
                expected.fillna(False).to_numpy(dtype=bool),
                actual.fillna(0).to_numpy(dtype=bool),
            ):
                raise ValueError(f"Existing special indicator differs: {indicator}")

    def fit(self, x: pd.DataFrame, y=None):
        _check_numeric_frame(x, self.names)
        if (
            len(self.names) != len(set(self.names))
            or not set(self.raw_names).issubset(self.names)
            or not set(self.special_names).issubset(self.raw_names)
            or any(
                source not in self.raw_names or indicator not in self.names
                for source, indicator in self.existing_missing
            )
            or any(
                source not in self.special_names or indicator not in self.names
                for source, indicator in self.existing_special
            )
        ):
            raise ValueError("Invalid P2 feature configuration")
        self._check_existing(x)
        seen = {
            x[source].isna().to_numpy().tobytes() for source, _ in self.existing_missing
        }
        missing_sources = []
        for name in self.raw_names:
            mask = x[name].isna().to_numpy()
            signature = mask.tobytes()
            if mask.any() and signature not in seen:
                missing_sources.append(name)
                seen.add(signature)
        existing_special_sources = {source for source, _ in self.existing_special}
        special_sources = [
            name for name in self.special_names if name not in existing_special_sources
        ]
        output = list(self.names)
        output += [f"{name}__missing" for name in missing_sources]
        output += [f"{name}__minus_one" for name in special_sources]
        if len(output) != len(set(output)):
            raise ValueError("P2 output names are not unique")
        self.feature_names_in_ = np.asarray(self.names, dtype=object)
        self.n_features_in_ = len(self.names)
        self.missing_sources_ = tuple(missing_sources)
        self.special_sources_ = tuple(special_sources)
        self.output_names_ = tuple(output)
        special_set = set(self.special_names)
        self.lineage_ = {
            name: {
                "source": name,
                "operation": "minus_one_to_missing"
                if name in special_set
                else "identity",
            }
            for name in self.names
        }
        for name in missing_sources:
            self.lineage_[f"{name}__missing"] = {
                "source": name,
                "operation": "is_missing",
            }
        for name in special_sources:
            self.lineage_[f"{name}__minus_one"] = {
                "source": name,
                "operation": "is_minus_one",
            }
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "output_names_")
        _check_numeric_frame(x, self.names)
        self._check_existing(x)
        result = x.copy()
        for name in self.special_names:
            result[name] = result[name].mask(result[name].eq(-1))
        for name in self.missing_sources_:
            result[f"{name}__missing"] = x[name].isna().astype("int8")
        for name in self.special_sources_:
            result[f"{name}__minus_one"] = x[name].eq(-1).astype("int8")
        return result.loc[:, self.output_names_]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "output_names_")
        if input_features is not None and tuple(input_features) != self.names:
            raise ValueError("Input feature names differ")
        return np.asarray(self.output_names_, dtype=object)


def load_p2_config(path: Path, names: list[str]) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("P2 configuration must be a mapping")
    raw_names = tuple(names[:19])
    special_names = tuple(config["minus_one_special"])
    existing_missing = tuple(config["existing_missing_indicators"].items())
    existing_special = tuple(config["existing_minus_one_indicators"].items())
    if (
        len(names) != 23
        or len(set(names)) != 23
        or len(special_names) != len(set(special_names))
        or not set(special_names).issubset(raw_names)
        or not all(
            source in raw_names and flag in names for source, flag in existing_missing
        )
        or not all(
            source in special_names and flag in names
            for source, flag in existing_special
        )
    ):
        raise ValueError("P2 configuration differs from research predictors")
    return {
        "raw_names": raw_names,
        "special_names": special_names,
        "existing_missing": existing_missing,
        "existing_special": existing_special,
    }


def make_baseline(
    model_id: str,
    names: list[str],
    *,
    max_iter: int,
    seed: int,
    p2_config: dict | None = None,
) -> Pipeline:
    if model_id not in {"M00", "M01", "M02"}:
        raise ValueError("Unsupported baseline model")
    steps = [("schema", NumericSchemaGuard(tuple(names)))]
    if model_id == "M02":
        if p2_config is None:
            raise ValueError("M02 needs P2 configuration")
        steps.append(("advanced", AdvancedNumericFeatures(tuple(names), **p2_config)))
    if model_id != "M00":
        steps.extend(
            [
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]
        )
        classifier = LogisticRegression(
            max_iter=max_iter, random_state=seed, class_weight=None
        )
    else:
        classifier = DummyClassifier(strategy="prior")
    return Pipeline([*steps, ("classifier", classifier)])


def binary_smoke_metrics(
    y_true: pd.Series | np.ndarray, probability: np.ndarray
) -> dict:
    y = np.asarray(y_true)
    p = np.asarray(probability, dtype=float)
    if (
        y.ndim != 1
        or p.ndim != 1
        or len(y) != len(p)
        or len(y) == 0
        or not np.isin(y, [0, 1]).all()
        or len(np.unique(y)) != 2
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError("Metrics need aligned binary labels and finite probabilities")
    auc = roc_auc_score(y, p)
    fpr, tpr, _ = roc_curve(y, p)
    n_top = math.ceil(len(y) * 0.1)
    cutoff = np.partition(p, len(p) - n_top)[len(p) - n_top]
    above = p > cutoff
    at_cutoff = p == cutoff
    remaining = n_top - int(above.sum())
    top_bad = float(y[above].sum()) + remaining * float(y[at_cutoff].mean())
    bad_rate = float(y.mean())
    expected_bad = float(p.sum())
    return {
        "roc_auc": float(auc),
        "gini": float(2 * auc - 1),
        "ks": float(np.max(tpr - fpr)),
        "average_precision": float(average_precision_score(y, p)),
        "lift_top_decile": float((top_bad / n_top) / bad_rate),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "observed_over_expected": float(y.sum() / expected_bad)
        if expected_bad > 0
        else None,
        "bad_rate": bad_rate,
        "mean_pd": float(p.mean()),
        "rows": len(y),
        "lift_top_rows": n_top,
    }


def weekly_binary_metrics(
    week: pd.Series | np.ndarray,
    y_true: pd.Series | np.ndarray,
    probability: np.ndarray,
) -> list[dict]:
    """Validation cohorts; explicitly mark metrics undefined for one class."""
    weeks = np.asarray(week)
    y = np.asarray(y_true)
    p = np.asarray(probability, dtype=float)
    if weeks.ndim != 1 or len(weeks) != len(y) or len(y) != len(p):
        raise ValueError("Weekly metrics require aligned observations")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all():
        raise ValueError("Weekly metrics need binary labels and finite probabilities")
    results = []
    for value in sorted(np.unique(weeks)):
        mask = weeks == value
        labels, scores = y[mask], p[mask]
        if len(np.unique(labels)) == 2:
            result = binary_smoke_metrics(labels, scores)
            result["undefined_reason"] = None
        else:
            expected = float(scores.sum())
            result = {
                "roc_auc": None,
                "gini": None,
                "ks": None,
                "average_precision": None,
                "lift_top_decile": None,
                "brier": float(brier_score_loss(labels, scores)),
                "log_loss": float(log_loss(labels, scores, labels=[0, 1])),
                "observed_over_expected": float(labels.sum() / expected)
                if expected > 0
                else None,
                "bad_rate": float(labels.mean()),
                "mean_pd": float(scores.mean()),
                "rows": len(labels),
                "lift_top_rows": math.ceil(len(labels) * 0.1),
                "undefined_reason": "single target class",
            }
        results.append({"week": int(value), **result})
    return results


def probability_distribution(probability: np.ndarray) -> dict:
    p = np.asarray(probability, dtype=float)
    if p.ndim != 1 or len(p) == 0 or not np.isfinite(p).all():
        raise ValueError("Probability distribution needs finite nonempty scores")
    return {
        "mean": float(p.mean()),
        "quantiles": {
            str(q): float(np.quantile(p, q))
            for q in (0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1)
        },
    }
