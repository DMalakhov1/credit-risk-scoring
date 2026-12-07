"""Focused checks for frozen calibration rules and saved bundle behavior."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from credit_risk import calibration
from credit_risk.calibration import CalibratedModel, clipped, reliability, select_method


class FixedBase:
    def predict_proba(self, x):
        bad = x["p"].to_numpy()
        return np.column_stack((1 - bad, bad))


def test_selection_prefers_simpler_within_fixed_threshold():
    preference = ["raw", "platt", "isotonic"]
    assert (
        select_method(
            {"raw": 0.10009, "platt": 0.10, "isotonic": 0.09999}, 0.0001, preference
        )
        == "raw"
    )
    assert (
        select_method(
            {"raw": 0.11, "platt": 0.10005, "isotonic": 0.10}, 0.0001, preference
        )
        == "platt"
    )
    assert (
        select_method(
            {"raw": 0.11, "platt": 0.10011, "isotonic": 0.10}, 0.0001, preference
        )
        == "isotonic"
    )


def test_clipping_and_invalid_probabilities():
    assert clipped([0, 0.4, 1], 1e-6).tolist() == [1e-6, 0.4, 1 - 1e-6]
    with pytest.raises(ValueError):
        clipped([np.nan], 1e-6)
    with pytest.raises(ValueError):
        clipped([-0.01], 1e-6)


def test_bundle_reload_and_train_only_calibrators(tmp_path):
    x_fit = pd.DataFrame({"p": [0.01, 0.02, 0.04, 0.1, 0.2, 0.4]})
    y_fit = np.array([0, 0, 0, 1, 0, 1])
    x_selection = pd.DataFrame({"p": [0.015, 0.08, 0.3]})
    y_selection = np.array([1, 0, 0])
    platt = LogisticRegression(C=np.inf).fit(
        np.log(x_fit["p"].to_numpy() / (1 - x_fit["p"].to_numpy())).reshape(-1, 1),
        y_fit,
    )
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(x_fit["p"], y_fit)
    for method, calibrator in (("raw", None), ("platt", platt), ("isotonic", isotonic)):
        bundle = CalibratedModel(FixedBase(), calibrator, method, 1e-6, ["p"])
        before = bundle.predict_proba(x_selection)
        path = tmp_path / f"{method}.joblib"
        joblib.dump(bundle, path)
        after = joblib.load(path).predict_proba(x_selection)
        np.testing.assert_array_equal(before, after)
        assert before.shape == (3, 2)
        assert (before[:, 1] > 0).all()
        with pytest.raises(ValueError):
            bundle.predict_proba(x_selection.rename(columns={"p": "q"}))
    # Evaluation labels are deliberately unrelated to the fitted calibrators.
    assert len(y_selection) == len(x_selection)


def test_reliability_counts_include_empty_bins():
    rows = reliability([0, 1, 0], [0.01, 0.02, 0.9], [0, 0.1, 0.5, 1])
    assert [row["count"] for row in rows] == [2, 0, 1]
    assert sum(row["bad_count"] for row in rows) == 1


def test_runner_fits_calibrators_only_on_81_to_83_and_rejects_bad_resume(
    tmp_path, monkeypatch
):
    config = tmp_path / "configs/calibration_standard.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(
        "expected_rows: 10\n"
        "fit_weeks: [81, 82, 83]\n"
        "selection_weeks: [84, 85]\n"
        "probability_clip_eps: 0.000001\n"
        "minimum_class_count_per_partition: 1\n"
        "log_loss_equivalence_absolute: 0.0001\n"
        "method_preference: [raw, platt, isotonic]\n"
        "reliability_bin_edges: [0, 0.5, 1]\n"
    )
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    for name in (
        "feature_mart_calibration.parquet",
        "04_feature_registry.csv",
        "04_derived_feature_spec.csv",
    ):
        (processed / name).write_bytes(b"synthetic metadata")
    (tmp_path / "configs/research_features.yaml").write_text("synthetic: true\n")
    x = pd.DataFrame({"p": [0.01, 0.15, 0.02, 0.2, 0.04, 0.4, 0.03, 0.3, 0.05, 0.5]})
    y = pd.Series([0, 1] * 5)
    metadata = pd.DataFrame(
        {
            "case_id": range(10),
            "WEEK_NUM": [81, 81, 82, 82, 83, 83, 84, 84, 85, 85],
        }
    )
    monkeypatch.setattr(
        calibration.psutil,
        "virtual_memory",
        lambda: type("RAM", (), {"available": 8 * 2**30})(),
    )
    monkeypatch.setattr(calibration, "research_predictors", lambda root: ["p"])
    monkeypatch.setattr(calibration, "SOURCE_PATHS", ())
    monkeypatch.setattr(
        calibration,
        "_base_model",
        lambda root, model_id, names: (
            FixedBase(),
            {"path": "synthetic", "sha256": "a" * 64, "run_hash": "synthetic"},
        ),
    )
    monkeypatch.setattr(calibration.pd, "read_parquet", lambda *args: x)
    monkeypatch.setattr(calibration.pd, "read_csv", lambda *args: pd.DataFrame())
    monkeypatch.setattr(
        calibration,
        "prepare_research_inputs",
        lambda *args, **kwargs: (x, y, metadata),
    )
    fitted = []
    original_isotonic = IsotonicRegression.fit

    def isotonic_fit(self, values, labels, *args, **kwargs):
        fitted.append(("isotonic", len(values), list(labels)))
        return original_isotonic(self, values, labels, *args, **kwargs)

    original_logistic = LogisticRegression.fit

    def logistic_fit(self, values, labels, *args, **kwargs):
        if len(values) == 6:
            fitted.append(("platt", len(values), list(labels)))
        return original_logistic(self, values, labels, *args, **kwargs)

    monkeypatch.setattr(IsotonicRegression, "fit", isotonic_fit)
    monkeypatch.setattr(LogisticRegression, "fit", logistic_fit)
    result = calibration.run_calibration(tmp_path, "M05")
    assert result["counts"]["fit"] == {"rows": 6, "bad": 3, "good": 3}
    assert result["counts"]["selection"] == {"rows": 4, "bad": 2, "good": 2}
    assert fitted == [("platt", 6, [0, 1] * 3), ("isotonic", 6, [0, 1] * 3)]
    assert calibration.run_calibration(tmp_path, "M05") == result
    assert len(fitted) == 2
    artifact = (
        processed
        / "calibration_standard"
        / result["run_hash"]
        / "M05.predictions.parquet"
    )
    artifact.write_bytes(b"corrupt checkpoint")
    with pytest.raises(ValueError, match="artifact hash differs"):
        calibration.run_calibration(tmp_path, "M05")
