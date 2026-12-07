"""P3 contract: Train-only bins, stable schema, and saved bad probabilities."""

import copy

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

pytest.importorskip("optbinning")
from optbinning import OptimalBinning

from credit_risk.baselines import NumericSchemaGuard
from credit_risk.p3 import P3OptimalWoE, TimedLogisticRegression
from credit_risk.woe import numeric_bin_labels, woe_iv_table


def _config() -> dict:
    return {
        "prebinning_method": "quantile",
        "solver": "cp",
        "max_n_prebins": 4,
        "min_prebin_size": 0.1,
        "min_bin_size": 0.1,
        "max_n_bins": 3,
        "min_bin_n_event": 1,
        "min_bin_n_nonevent": 1,
        "time_limit_seconds": 3,
        "monotonic_trend": None,
        "woe_smoothing_alpha": 0.5,
        "special_minus_one": ("dpd",),
    }


def _data() -> tuple[pd.DataFrame, np.ndarray]:
    x = pd.DataFrame(
        {
            "dpd": [-1, np.nan, *np.arange(18, dtype=float)],
            "binary": [0, 1] * 10,
            "constant": [5] * 20,
        }
    )
    y = np.array([0, 1] + [0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    return x, y


def test_own_woe_matches_optbinning_for_same_bins() -> None:
    x = np.arange(20, dtype=float)
    y = np.array([0] * 7 + [1] * 3 + [0] * 3 + [1] * 7)
    library = OptimalBinning(
        name="x",
        prebinning_method="quantile",
        solver="cp",
        user_splits=[10.0],
        user_splits_fixed=[True],
        min_prebin_size=0.1,
        max_n_bins=2,
        monotonic_trend=None,
        time_limit=3,
    ).fit(x, y)
    assert library.status == "OPTIMAL"
    rows, iv = woe_iv_table(
        numeric_bin_labels(x, library.splits),
        y,
        alpha=0,
        bin_order=["bin_0", "bin_1", "missing"],
    )
    table = library.binning_table.build()
    for own, library_woe in zip(rows[:2], table["WoE"].iloc[:2], strict=True):
        assert own["woe"] == pytest.approx(library_woe)
    assert iv == pytest.approx(library.binning_table.iv)


def test_p3_pipeline_contract_and_reproducibility(tmp_path) -> None:
    x, y = _data()
    names = tuple(x.columns)
    transformer = P3OptimalWoE(names, _config())
    assert clone(transformer).get_params() == transformer.get_params()
    model = Pipeline(
        [
            ("schema", NumericSchemaGuard(names)),
            ("binning", transformer),
            ("classifier", TimedLogisticRegression(max_iter=200, random_state=42)),
        ]
    )
    model.fit(x, y)
    fitted = model.named_steps["binning"]
    assert tuple(fitted.tables_) == names
    assert fitted.get_feature_names_out().tolist() == [f"woe__{n}" for n in names]
    assert fitted.tables_["constant"]["n_regular_bins"] == 1
    assert fitted.tables_["binary"]["n_regular_bins"] == 2
    assert fitted.tables_["binary"]["parameters"]["user_splits_fixed"] == [True]
    assert fitted.tables_["dpd"]["rows"][-2]["bin"] == "special_-1"
    assert fitted.tables_["dpd"]["rows"][-1]["bin"] == "missing"
    assert model.named_steps["classifier"].classes_.tolist() == [0, 1]
    assert np.isfinite(model.predict_proba(x)[:, 1]).all()
    before = copy.deepcopy(fitted.tables_)
    new = pd.DataFrame(
        {"dpd": [-100.0, 1000.0, np.nan], "binary": [0, 1, 0], "constant": [5] * 3}
    )
    assert np.isfinite(model.predict_proba(new)[:, 1]).all()
    assert fitted.tables_ == before  # Validation-like transform never refits.
    with pytest.raises(ValueError):
        model.predict_proba(new[list(names[::-1])])
    path = tmp_path / "m03.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(
        joblib.load(path).predict_proba(new), model.predict_proba(new)
    )
    repeated = clone(model).fit(x, y)
    np.testing.assert_array_equal(repeated.predict_proba(x), model.predict_proba(x))


def test_sparse_binary_is_explicitly_merged_when_class_minimum_fails() -> None:
    x, y = _data()
    x = x[["binary"]].copy()
    x["binary"] = 0
    x.loc[0, "binary"] = 1
    config = _config()
    config["special_minus_one"] = ()
    fitted = P3OptimalWoE(("binary",), config).fit(x, y)
    assert fitted.tables_["binary"]["n_regular_bins"] == 1
    assert (
        fitted.tables_["binary"]["binary_split_reason"]
        == "merged_insufficient_train_class_or_size"
    )
    assert np.isfinite(fitted.transform(x).to_numpy()).all()


def test_quantile_prebinning_is_repeatable_above_sklearn_subsample_limit() -> None:
    rng = np.random.default_rng(42)
    values = rng.random(200_010)
    x = pd.DataFrame({"amount": values})
    y = rng.binomial(1, 0.2 + 0.5 * values)
    config = _config()
    config["special_minus_one"] = ()
    first = P3OptimalWoE(("amount",), config).fit(x, y)
    second = P3OptimalWoE(("amount",), config).fit(x, y)
    assert first.tables_["amount"]["parameters"]["subsample"] is None
    assert first.tables_["amount"]["splits"] == second.tables_["amount"]["splits"]
    assert first.tables_["amount"]["rows"] == second.tables_["amount"]["rows"]
