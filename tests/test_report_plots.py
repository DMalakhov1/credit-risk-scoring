"""Small synthetic fixtures for saved-result chart execution."""

import pandas as pd

from credit_risk import report_plots


def test_core_report_plots_render_from_synthetic_saved_results(tmp_path):
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    for split, week in (
        ("train", 50),
        ("validation", 72),
        ("calibration", 81),
        ("oot", 86),
    ):
        pd.DataFrame({"WEEK_NUM": [week, week], "target": [0, 1]}).to_parquet(
            processed / f"feature_mart_{split}.parquet", index=False
        )
    models = {
        name: {
            "calibrated_metrics": {"gini": 0.4},
            "raw_reliability": [{"count": 2, "mean_pd": 0.05, "observed_br": 0.1}],
            "calibrated_reliability": [
                {"count": 2, "mean_pd": 0.08, "observed_br": 0.1}
            ],
        }
        for name in ("M04", "M05", "M07")
    }
    base = {
        name: {
            "approval_rate": 0.5,
            "expected_approved_br": 0.01,
            "expected_profit": 0.1,
        }
        for name in models
    }
    data = {
        "root": tmp_path,
        "standard": {"M00": {"validation": {"gini": 0.3}}},
        "models": models,
        "bootstrap": {
            "pairs": {
                "M05_minus_M07": {
                    "difference": 0.01,
                    "ci_low": -0.02,
                    "ci_high": 0.03,
                }
            }
        },
        "policies": {
            "base_policies": base,
            "scenarios": [
                {
                    "model": name,
                    "approval_rate": 0.5,
                    "expected_approved_br": 0.01,
                }
                for name in models
            ],
        },
    }
    for name, function in (
        ("temporal", report_plots._temporal),
        ("models", report_plots._models),
        ("bootstrap", report_plots._bootstrap),
        ("calibration", report_plots._calibration),
        ("policy", report_plots._policy),
    ):
        path = tmp_path / f"{name}.png"
        function(data, path)
        assert path.stat().st_size > 1000
