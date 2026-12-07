"""Synthetic P1/P2 schema, special-state and metric invariants."""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning

from credit_risk.baselines import (
    binary_smoke_metrics,
    load_p2_config,
    make_baseline,
    probability_distribution,
    weekly_binary_metrics,
)
from credit_risk.temporal_marts import research_predictors

ROOT = Path(__file__).resolve().parents[1]
NAMES = research_predictors(ROOT)
P2 = load_p2_config(ROOT / "configs/baseline_p2.yaml", NAMES)


def input_frame() -> pd.DataFrame:
    values = np.arange(12, dtype=float)
    x = pd.DataFrame({name: values + 1 for name in NAMES})
    for name in NAMES[:5]:
        x.loc[[0, 1], name] = np.nan
    x.loc[[2, 3], "maxdbddpdlast1m_3658939P"] = np.nan
    x.loc[[4, 5], "maxdbddpdlast1m_3658939P"] = -1
    x.loc[6, "avgdbddpdlast24m_3658932P"] = np.nan
    x.loc[1, "avgdbddpdlast24m_3658932P"] = -1
    x.loc[7, "maxdbddpdtollast12m_3658940P"] = np.nan
    x.loc[2, "maxdbddpdtollast12m_3658940P"] = -1
    x.loc[8, "maxdbddpdtollast6m_4187119P"] = np.nan
    x.loc[3, "maxdbddpdtollast6m_4187119P"] = -1
    for name in (
        "numberofqueries_373L",
        "days120_123L",
        "days180_256L",
        "days30_165L",
        "days90_310L",
    ):
        x.loc[[9, 10], name] = np.nan
    x.loc[11, "numinstpaidlate1d_3546852L"] = np.nan
    x["dpd_last12m_missing"] = x["maxdpdlast12m_727P"].isna().astype(float)
    x["dpd_last1m_missing"] = x["maxdbddpdlast1m_3658939P"].isna().astype(float)
    x["dpd_last1m_minus_one"] = (
        x["maxdbddpdlast1m_3658939P"]
        .eq(-1)
        .where(x["maxdbddpdlast1m_3658939P"].notna())
        .astype(float)
    )
    x["log1p_requested_amount"] = np.log1p(x["credamount_770A"])
    return x[NAMES]


@pytest.mark.parametrize("model_id", ["M00", "M01", "M02"])
def test_baseline_contract_clone_schema_and_serialization(
    model_id: str, tmp_path: Path
) -> None:
    x = input_frame()
    y = pd.Series([0, 1] * 6)
    model = make_baseline(model_id, NAMES, max_iter=200, seed=42, p2_config=P2)
    fitted = clone(model).fit(x, y)
    assert model.named_steps["schema"].__dict__.get("feature_names_in_") is None
    assert fitted.named_steps["classifier"].classes_.tolist() == [0, 1]
    p = fitted.predict_proba(x)[:, 1]
    assert p.shape == (len(x),)
    assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
    assert fitted.predict_proba(x)[:, 0] == pytest.approx(1 - p)
    with pytest.raises(ValueError, match="schema or column order"):
        fitted.predict_proba(x[NAMES[::-1]])
    with pytest.raises(ValueError, match="Infinite"):
        fitted.predict_proba(x.assign(**{NAMES[0]: np.inf}))
    path = tmp_path / "model.joblib"
    joblib.dump(fitted, path)
    assert joblib.load(path).predict_proba(x)[:, 1] == pytest.approx(p, abs=1e-12)
    assert clone(model).fit(x, y).predict_proba(x)[:, 1] == pytest.approx(p, abs=1e-12)


def test_p2_train_only_names_missing_special_and_lineage() -> None:
    x = input_frame()
    y = pd.Series([0, 1] * 6)
    model = make_baseline("M02", NAMES, max_iter=200, seed=42, p2_config=P2)
    model.fit(x, y)
    advanced = model.named_steps["advanced"]
    names = model[:-1].get_feature_names_out().tolist()
    assert len(names) == len(set(names))
    assert names[:23] == NAMES
    assert "maxdpdfrom6mto36m_3546853P__missing" not in names
    assert "maxdpdlast12m_727P__missing" not in names
    assert "maxdbddpdlast1m_3658939P__missing" not in names
    assert "maxdbddpdlast1m_3658939P__minus_one" not in names
    assert "numberofqueries_373L__missing" in names
    assert "days120_123L__missing" not in names
    assert "avgdbddpdlast24m_3658932P__minus_one" in names
    assert advanced.lineage_["avgdbddpdlast24m_3658932P__minus_one"] == {
        "source": "avgdbddpdlast24m_3658932P",
        "operation": "is_minus_one",
    }
    transformed = advanced.transform(x)
    assert pd.isna(transformed.loc[1, "avgdbddpdlast24m_3658932P"])
    assert transformed.loc[1, "avgdbddpdlast24m_3658932P__minus_one"] == 1
    assert np.isfinite(model[:-1].transform(x)).all()
    medians = model.named_steps["impute"].statistics_.copy()
    validation = x.copy()
    validation.loc[0, "avgdbddpdlast24m_3658932P"] = 1_000_000
    model.predict_proba(validation)
    np.testing.assert_array_equal(model.named_steps["impute"].statistics_, medians)
    assert model[:-1].get_feature_names_out().tolist() == names
    with pytest.raises(ValueError, match="Existing missing indicator differs"):
        model.predict_proba(x.assign(dpd_last12m_missing=0))


def test_p1_train_median_is_not_refitted_on_validation() -> None:
    x = input_frame()
    model = make_baseline("M01", NAMES, max_iter=200, seed=42)
    model.fit(x, pd.Series([0, 1] * 6))
    before = model.named_steps["impute"].statistics_.copy()
    validation = x.copy()
    validation.loc[2, NAMES[0]] = 10_000_000
    model.predict_proba(validation)
    np.testing.assert_array_equal(model.named_steps["impute"].statistics_, before)
    assert model[:-1].get_feature_names_out().tolist() == NAMES


def test_fast_metrics_known_values_and_invalid_cases() -> None:
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1])
    result = binary_smoke_metrics(y, p)
    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["gini"] == pytest.approx(0.5)
    assert result["ks"] == pytest.approx(0.5)
    assert result["average_precision"] == pytest.approx(5 / 6)
    assert result["lift_top_decile"] == pytest.approx(2)
    assert result["brier"] == pytest.approx(0.325)
    assert result["observed_over_expected"] == pytest.approx(1)
    assert result["bad_rate"] == pytest.approx(0.5)
    assert result["mean_pd"] == pytest.approx(0.5)
    assert result["lift_top_rows"] == 1
    assert np.isfinite(result["log_loss"])
    assert binary_smoke_metrics(y, np.full(4, 0.5))["lift_top_decile"] == pytest.approx(
        1
    )
    with pytest.raises(ValueError):
        binary_smoke_metrics([0, 0], [0.1, 0.2])
    with pytest.raises(ValueError):
        binary_smoke_metrics(y, [0.1, 0.2, np.nan, 0.4])


def test_weekly_metrics_marks_single_class_and_keeps_order() -> None:
    rows = weekly_binary_metrics(
        [73, 72, 72, 73], [0, 0, 1, 0], np.array([0.1, 0.2, 0.8, 0.3])
    )
    assert [row["week"] for row in rows] == [72, 73]
    assert rows[0]["roc_auc"] == pytest.approx(1)
    assert rows[0]["undefined_reason"] is None
    assert rows[1]["roc_auc"] is None
    assert rows[1]["ks"] is None
    assert rows[1]["undefined_reason"] == "single target class"
    assert rows[1]["bad_rate"] == 0
    assert rows[1]["mean_pd"] == pytest.approx(0.2)
    assert probability_distribution(np.array([0.1, 0.9]))["quantiles"][
        "0.5"
    ] == pytest.approx(0.5)


def test_convergence_warning_is_observable() -> None:
    x = input_frame()
    model = make_baseline("M01", NAMES, max_iter=1, seed=42)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x, pd.Series([0, 1] * 6))
    assert any(issubclass(w.category, ConvergenceWarning) for w in caught)
