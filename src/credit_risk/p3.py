"""Train-fitted OptimalBinning boundaries with explicit smoothed WoE mapping."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted

from .baselines import _check_numeric_frame
from .woe import numeric_bin_labels, woe_iv_table


def load_p3_config(path: Path, names: list[str]) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("P3 configuration must be a mapping")
    config = dict(raw)
    specials = tuple(config.pop("special_minus_one"))
    if (
        len(names) != 23
        or len(set(names)) != 23
        or len(specials) != 4
        or len(set(specials)) != 4
        or not set(specials).issubset(names[:19])
        or config["prebinning_method"] != "quantile"
        or config["solver"] != "cp"
        or config["monotonic_trend"] is not None
        or not 1 <= config["max_n_bins"] <= config["max_n_prebins"] <= 20
        or not 0 < config["min_prebin_size"] <= 0.2
        or not 0 < config["min_bin_size"] <= 0.2
        or config["min_bin_n_event"] < 1
        or config["min_bin_n_nonevent"] < 1
        or not 0 < config["time_limit_seconds"] <= 30
        or not 0 < config["woe_smoothing_alpha"] <= 1
    ):
        raise ValueError("P3 configuration violates FAST research limits")
    return {**config, "special_minus_one": specials}


def _monotonicity_reversals(rows: list[dict]) -> int:
    rates = [
        row["bad_rate"]
        for row in rows
        if row["bin"].startswith("bin_") and row["count"]
    ]
    signs = np.sign(np.diff(rates))
    nonzero = signs[signs != 0]
    return int(np.sum(nonzero[1:] != nonzero[:-1]))


class P3OptimalWoE(TransformerMixin, BaseEstimator):
    """Preserve every numeric input; never perform IV-based selection."""

    def __init__(self, names: tuple[str, ...], config: dict):
        self.names = names
        self.config = config

    def fit(self, x: pd.DataFrame, y: pd.Series | np.ndarray):
        from optbinning import OptimalBinning

        _check_numeric_frame(x, self.names)
        labels = np.asarray(y)
        if (
            len(labels) != len(x)
            or not np.isin(labels, [0, 1]).all()
            or len(np.unique(labels)) != 2
        ):
            raise ValueError("P3 fit requires aligned binary Train target")
        self.feature_names_in_ = np.asarray(self.names, dtype=object)
        self.n_features_in_ = len(self.names)
        self.output_names_ = tuple(f"woe__{name}" for name in self.names)
        self.lineage_ = {
            f"woe__{name}": {"source": name, "operation": "optimal_bin_smoothed_woe"}
            for name in self.names
        }
        self.binners_ = {}
        self.tables_ = {}
        special_names = set(self.config["special_minus_one"])
        started = time.perf_counter()
        for name in self.names:
            special_values = (-1,) if name in special_names else ()
            raw_values = x[name].to_numpy(dtype=float, na_value=np.nan)
            regular_values = raw_values[np.isfinite(raw_values)]
            if special_values:
                regular_values = regular_values[regular_values != -1]
            unique_regular = np.unique(regular_values)
            binary_split_reason = None
            options = {
                "name": name,
                "dtype": "numerical",
                "prebinning_method": self.config["prebinning_method"],
                "solver": self.config["solver"],
                "max_n_prebins": self.config["max_n_prebins"],
                "min_prebin_size": self.config["min_prebin_size"],
                "min_bin_size": self.config["min_bin_size"],
                "max_n_bins": self.config["max_n_bins"],
                "min_bin_n_event": self.config["min_bin_n_event"],
                "min_bin_n_nonevent": self.config["min_bin_n_nonevent"],
                "monotonic_trend": self.config["monotonic_trend"],
                "time_limit": self.config["time_limit_seconds"],
                "special_codes": list(special_values) or None,
                # sklearn quantile prebinning otherwise samples 200k rows at random.
                "subsample": None,
            }
            if len(unique_regular) == 2:
                supported = all(
                    int(((raw_values == value) & (labels == target)).sum())
                    >= self.config[
                        "min_bin_n_event" if target else "min_bin_n_nonevent"
                    ]
                    for value in unique_regular
                    for target in (0, 1)
                ) and all(
                    int((raw_values == value).sum())
                    >= self.config["min_bin_size"] * len(raw_values)
                    for value in unique_regular
                )
                if supported:
                    midpoint = float(unique_regular[0] / 2 + unique_regular[1] / 2)
                    options["user_splits"] = [midpoint]
                    options["user_splits_fixed"] = [True]
                    binary_split_reason = "fixed_two_values"
                else:
                    binary_split_reason = "merged_insufficient_train_class_or_size"
            binner = OptimalBinning(**options)
            feature_started = time.perf_counter()
            try:
                binner.fit(raw_values, labels)
            except Exception as error:
                raise ValueError(
                    f"OptimalBinning failed for {name}: {error}"
                ) from error
            fit_seconds = time.perf_counter() - feature_started
            if binner.status not in {"OPTIMAL", "FEASIBLE"}:
                raise ValueError(f"OptimalBinning status for {name}: {binner.status}")
            splits = np.asarray(binner.splits, dtype=float)
            bin_labels = numeric_bin_labels(
                x[name], splits, special_values=special_values
            )
            order = [f"bin_{index}" for index in range(len(splits) + 1)]
            if special_values:
                order.append("special_-1")
            order.append("missing")
            rows, iv = woe_iv_table(
                bin_labels,
                labels,
                alpha=self.config["woe_smoothing_alpha"],
                bin_order=order,
            )
            edges = np.concatenate(([-np.inf], splits, [np.inf]))
            for index, row in enumerate(rows[: len(splits) + 1]):
                row["lower_bound"] = (
                    float(edges[index]) if np.isfinite(edges[index]) else None
                )
                row["upper_bound"] = (
                    float(edges[index + 1]) if np.isfinite(edges[index + 1]) else None
                )
            for row in rows[len(splits) + 1 :]:
                row["lower_bound"] = row["upper_bound"] = None
            for row in rows:
                if (
                    row["count"]
                    and row["bin"].startswith("bin_")
                    and (
                        row["good"] < self.config["min_bin_n_nonevent"]
                        or row["bad"] < self.config["min_bin_n_event"]
                    )
                ):
                    raise ValueError(f"Regular bin class minimum violated: {name}")
            library_table = binner.binning_table
            library_table.build()
            self.binners_[name] = binner
            self.tables_[name] = {
                "status": binner.status,
                "parameters": options,
                "splits": splits.tolist(),
                "n_regular_bins": len(splits) + 1,
                "binary_split_reason": binary_split_reason,
                "rows": rows,
                "iv_smoothed": float(iv),
                "iv_library_unsmoothed": float(library_table.iv),
                "zero_class_smoothed_bins": [
                    row["bin"] for row in rows if row["zero_class_smoothed"]
                ],
                "monotonicity_reversals": _monotonicity_reversals(rows),
                "fit_seconds": fit_seconds,
            }
        self.fit_seconds_ = time.perf_counter() - started
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "tables_")
        _check_numeric_frame(x, self.names)
        values = {}
        special_names = set(self.config["special_minus_one"])
        for name, output in zip(self.names, self.output_names_, strict=True):
            table = self.tables_[name]
            labels = numeric_bin_labels(
                x[name],
                table["splits"],
                special_values=(-1,) if name in special_names else (),
            )
            mapping = {row["bin"]: row["woe"] for row in table["rows"]}
            transformed = (
                pd.Series(labels, index=x.index).map(mapping).to_numpy(dtype=float)
            )
            if not np.isfinite(transformed).all():
                raise ValueError(f"P3 produced nonfinite or unknown bin: {name}")
            values[output] = transformed
        return pd.DataFrame(values, index=x.index)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "output_names_")
        if input_features is not None and tuple(input_features) != self.names:
            raise ValueError("P3 input feature names differ")
        return np.asarray(self.output_names_, dtype=object)


class TimedLogisticRegression(LogisticRegression):
    """Identical estimator settings with a saved fit-only timer."""

    def fit(self, x, y, sample_weight=None):
        started = time.perf_counter()
        result = super().fit(x, y, sample_weight=sample_weight)
        self.fit_seconds_ = time.perf_counter() - started
        return result
