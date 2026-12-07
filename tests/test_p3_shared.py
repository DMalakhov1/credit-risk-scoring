"""Behavior lock for historical P3 construction before shared extraction."""

import copy

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

pytest.importorskip("optbinning")

from credit_risk import p3_standard
from credit_risk.baselines import NumericSchemaGuard, binary_smoke_metrics
from credit_risk.p3 import P3OptimalWoE, TimedLogisticRegression
from credit_risk.p3_shared import (
    build_p3_pipeline,
    p3_diagnostics,
    p3_trial_complete,
    write_p3_trial,
)
from credit_risk.p3_standard import _model as historical_standard_model
from credit_risk.woe_selection import train_woe_diagnostics


def _fixture():
    x = pd.DataFrame(
        {
            "dpd": [-1.0, np.nan, *np.arange(22, dtype=float)],
            "amount": np.arange(24, dtype=float),
            "amount_copy": np.arange(24, dtype=float),
            "constant": [5.0] * 24,
        }
    )
    y = pd.Series(
        [0, 1] + [0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    )
    config = {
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
    return x, y, config


def _historical_fast_model(names, config):
    # Exact three steps embedded in p3_fast.run_p3_fast, with fixture parameters.
    return Pipeline(
        [
            ("schema", NumericSchemaGuard(names)),
            ("binning", P3OptimalWoE(names, config)),
            (
                "classifier",
                TimedLogisticRegression(
                    max_iter=200, random_state=42, class_weight=None
                ),
            ),
        ]
    )


@pytest.fixture(scope="module")
def historical_models():
    x, y, config = _fixture()
    names = tuple(x)
    fast = _historical_fast_model(names, config).fit(x, y)
    standard = historical_standard_model(list(names), config, selected=False).fit(x, y)
    selected = historical_standard_model(list(names), config, selected=True).fit(x, y)
    return x, y, config, fast, standard, selected


def test_historical_fast_standard_pipeline_behavior_lock(tmp_path, historical_models):
    x, y, _, fast, standard, selected = historical_models
    names = tuple(x)
    assert list(fast.named_steps) == ["schema", "binning", "classifier"]
    assert list(standard.named_steps) == ["schema", "binning", "classifier"]
    assert list(selected.named_steps) == [
        "schema",
        "binning",
        "selection",
        "classifier",
    ]
    assert fast.feature_names_in_.tolist() == list(names)
    for model in (fast, standard, selected):
        binning = model.named_steps["binning"]
        assert binning.get_feature_names_out().tolist() == [f"woe__{n}" for n in names]
        assert binning.tables_["dpd"]["rows"][-2]["bin"] == "special_-1"
        assert binning.tables_["dpd"]["rows"][-1]["bin"] == "missing"
        assert binning.lineage_["woe__dpd"]["source"] == "dpd"
        assert np.isfinite(model.predict_proba(x)[:, 1]).all()
    left = fast.named_steps["binning"]
    right = standard.named_steps["binning"]
    for name in names:
        for key in ("parameters", "splits", "rows", "iv_smoothed"):
            assert left.tables_[name][key] == right.tables_[name][key]
    pd.testing.assert_frame_equal(left.transform(x), right.transform(x))
    assert (
        selected.named_steps["selection"].excluded_["woe__amount_copy"]["retained"]
        == "woe__amount"
    )
    assert (
        selected.named_steps["selection"].excluded_["woe__constant"]["reason"]
        == "constant_train_woe"
    )
    heldout = x.iloc[:3].copy()
    heldout.loc[0, "dpd"] = np.nan
    before = copy.deepcopy(left.tables_)
    fast.predict_proba(heldout)
    assert left.tables_ == before
    for model in (fast, standard, selected):
        path = (
            tmp_path
            / f"{len(model.steps)}-{model.named_steps['classifier'].max_iter}.joblib"
        )
        joblib.dump(model, path)
        np.testing.assert_array_equal(
            joblib.load(path).predict_proba(heldout), model.predict_proba(heldout)
        )


def test_new_factory_writer_and_resume_match_historical(tmp_path, historical_models):
    x, y, config, old_fast, old_standard, old_selected = historical_models
    names = list(x)
    fast = build_p3_pipeline(names, config, {"logistic_max_iter": 200}, seed=42).fit(
        x, y
    )
    standard = build_p3_pipeline(
        names, config, {"logistic_max_iter": 1000}, seed=42, selected=True
    ).fit(x, y)
    unselected = build_p3_pipeline(
        names, config, {"logistic_max_iter": 1000}, seed=42
    ).fit(x, y)
    assert list(unselected.named_steps) == list(old_standard.named_steps)
    assert unselected.named_steps["classifier"].get_params(
        deep=False
    ) == old_standard.named_steps["classifier"].get_params(deep=False)
    max_difference = 0.0
    for old, new in (
        (old_fast, fast),
        (old_standard, unselected),
        (old_selected, standard),
    ):
        assert list(old.named_steps) == list(new.named_steps)
        old_bin, new_bin = old.named_steps["binning"], new.named_steps["binning"]
        for name in names:
            for key in ("parameters", "splits", "rows", "iv_smoothed"):
                assert old_bin.tables_[name][key] == new_bin.tables_[name][key]
        pd.testing.assert_frame_equal(old_bin.transform(x), new_bin.transform(x))
        old_lr, new_lr = old.named_steps["classifier"], new.named_steps["classifier"]
        max_difference = max(
            max_difference,
            float(np.max(np.abs(old_lr.coef_ - new_lr.coef_))),
            float(np.max(np.abs(old.predict_proba(x) - new.predict_proba(x)))),
        )
        diagnostics = p3_diagnostics(new)
        assert diagnostics["output_feature_names"] == (
            list(old.named_steps["selection"].selected_names_)
            if "selection" in old.named_steps
            else old_bin.get_feature_names_out().tolist()
        )
        assert diagnostics["lineage"] == {
            n: old_bin.lineage_[n] for n in diagnostics["output_feature_names"]
        }
        assert diagnostics["coefficients"]["intercept"] == float(old_lr.intercept_[0])
        assert diagnostics["estimator_params"] == old_lr.get_params(deep=False)
    assert max_difference <= 1e-12
    print(f"max coefficient/PD difference: {max_difference:.3g}")
    weeks = pd.Series([50] * 12 + [51] * 12)
    woe_train = old_selected.named_steps["binning"].transform(x)
    iv = {
        f"woe__{name}": table["iv_smoothed"]
        for name, table in old_selected.named_steps["binning"].tables_.items()
    }
    selector = standard.named_steps["selection"]
    plan = {
        "selected_names": list(selector.selected_names_),
        "excluded": selector.excluded_,
        "plan_hash": "synthetic-train-only",
        "before": train_woe_diagnostics(woe_train, weeks, iv),
        "after": train_woe_diagnostics(
            selector.transform(woe_train),
            weeks,
            {name: iv[name] for name in selector.selected_names_},
        ),
    }
    assert plan["before"]["vif"]["woe__amount"] == "inf"
    assert "woe__amount_copy" not in plan["after"]["vif"]
    assert (
        p3_diagnostics(standard, selection_plan=plan)["selection_excluded"]
        == plan["excluded"]
    )
    fast_dir, standard_dir = tmp_path / "fast", tmp_path / "standard"
    fast_result = write_p3_trial(
        fast_dir,
        "M03",
        "synthetic-fast",
        "FAST",
        fast,
        x,
        y,
        weeks,
        x,
        y,
        weeks,
    )
    standard_result = write_p3_trial(
        standard_dir,
        "M04",
        "synthetic-standard",
        "STANDARD",
        standard,
        x,
        y,
        weeks,
        x,
        y,
        weeks,
        selection_plan=plan,
    )
    m03_result = write_p3_trial(
        standard_dir,
        "M03",
        "synthetic-standard",
        "STANDARD",
        unselected,
        x,
        y,
        weeks,
        x,
        y,
        weeks,
    )
    for result in (fast_result, standard_result):
        assert {
            "binning_diagnostics",
            "coefficients",
            "lineage",
            "convergence",
            "fit_warnings",
        } <= result.keys()
    assert fast_result["validation"] == binary_smoke_metrics(
        y, old_fast.predict_proba(x)[:, 1]
    )
    assert standard_result["validation"] == binary_smoke_metrics(
        y, old_selected.predict_proba(x)[:, 1]
    )
    assert m03_result["validation"] == binary_smoke_metrics(
        y, old_standard.predict_proba(x)[:, 1]
    )
    assert (
        m03_result["binning_diagnostics"]["dpd"]["iv_smoothed"]
        == standard_result["binning_diagnostics"]["dpd"]["iv_smoothed"]
    )
    assert p3_trial_complete(fast_dir, "M03", "synthetic-fast", "FAST")
    assert not p3_trial_complete(fast_dir, "M03", "wrong-run", "FAST")
    assert p3_trial_complete(standard_dir, "M04", "synthetic-standard", "STANDARD")
    assert p3_trial_complete(standard_dir, "M03", "synthetic-standard", "STANDARD")
    assert p3_standard._completed(standard_dir, "M04", "synthetic-standard")
    with pytest.raises(FileExistsError):
        write_p3_trial(
            fast_dir, "M03", "synthetic-fast", "FAST", fast, x, y, weeks, x, y, weeks
        )
    fast_model = fast_dir / "M03.joblib"
    fast_model.write_bytes(fast_model.read_bytes() + b"tampered")
    assert not p3_trial_complete(fast_dir, "M03", "synthetic-fast", "FAST")
    prediction = standard_dir / "M04.validation_predictions.parquet"
    prediction.write_bytes(prediction.read_bytes() + b"tampered")
    assert not p3_trial_complete(standard_dir, "M04", "synthetic-standard", "STANDARD")
    assert not p3_standard._completed(standard_dir, "M04", "synthetic-standard")


def test_new_factory_and_selection_plan_fail_closed(historical_models):
    x, _, config, _, _, selected = historical_models
    with pytest.raises(ValueError, match="Invalid P3 profile"):
        build_p3_pipeline(list(x), config, {}, seed=42)
    with pytest.raises(ValueError, match="Invalid P3 profile"):
        build_p3_pipeline(["dpd", "dpd"], config, {"logistic_max_iter": 200}, seed=42)
    with pytest.raises(ValueError, match="selection plan differs"):
        p3_diagnostics(selected, selection_plan={"selected_names": ["wrong"]})
