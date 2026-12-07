"""Synthetic checks for read-only report formatting and feature lineage."""

import json

import pandas as pd
import pytest

from credit_risk.compute import sha256_file
from credit_risk.report import (
    FREEZE_ID,
    OOT_RUN,
    _table,
    generate_reports,
    load_verified_report_manifest,
    model_card,
    validation_report,
)


def test_markdown_table_escapes_cells():
    text = _table(["Name", "Value"], [["a|b", "first\nsecond"]])
    assert "a/b" in text
    assert "first second" in text


def test_validation_report_reads_metric_values_from_data():
    metric = {
        "roc_auc": 0.73,
        "gini": 0.46,
        "ks": 0.34,
        "average_precision": 0.06,
        "lift_top_decile": 3.3,
        "brier": 0.02,
        "log_loss": 0.09,
        "observed_over_expected": 0.85,
        "bad_rate": 0.021,
        "mean_pd": 0.024,
    }
    bundle = {
        "freeze": {"freeze_id": "fixed"},
        "oot": {"run_hash": "holdout", "rows": 100, "bad": 2, "good": 98},
        "standard": {"M04": {"train_rows": 80, "validation": {"rows": 10, **metric}}},
        "calibration": {
            "M04": {
                "counts": {"fit": {"rows": 4}, "selection": {"rows": 6}},
                "chosen_method": "platt",
            }
        },
        "models": {
            "M04": {
                "calibrated_metrics": metric,
                "calibrated_calibration_line": {"intercept": 0.1, "slope": 1.1},
            }
        },
        "bootstrap": {"pairs": {}},
        "monitoring": {"backtesting": []},
    }
    text = validation_report(bundle)
    assert "0.4600" in text
    assert "0.09000" in text
    assert "holdout" in text
    bundle["models"]["M04"]["calibrated_metrics"] = {**metric, "gini": 0.52}
    assert "0.5200" in validation_report(bundle)


def test_model_card_uses_dictionary_and_derived_spec():
    bundle = {
        "freeze": {"freeze_id": "fixed", "input_schema": ["raw", "derived"]},
        "oot": {"run_hash": "holdout"},
        "registry": pd.DataFrame(
            {
                "feature_name": ["raw"],
                "research_status": ["research_eligible"],
                "point_in_time_verified": [False],
            }
        ),
        "dictionary": pd.DataFrame(
            {"feature_name": ["raw"], "economic_meaning": ["Raw meaning"]}
        ),
        "derived_spec": pd.DataFrame(
            {"feature_name": ["derived"], "economic_rationale": ["Derived rationale"]}
        ),
    }
    text = model_card(bundle)
    assert "Raw meaning" in text
    assert "Derived rationale" in text
    assert "derived research_eligible" in text


def test_generated_report_manifest_rejects_tampering(tmp_path):
    source = tmp_path / "data/processed/oot_validation" / OOT_RUN / "manifest.json"
    source.parent.mkdir(parents=True)
    source.write_text("frozen OOT")
    report = tmp_path / "reports/validation_report.md"
    report.parent.mkdir()
    report.write_text("verified report")
    manifest = {
        "freeze_id": FREEZE_ID,
        "oot_run": OOT_RUN,
        "source_manifest_sha256": sha256_file(source),
        "files_sha256": {"reports/validation_report.md": sha256_file(report)},
    }
    (tmp_path / "reports/report_manifest.json").write_text(json.dumps(manifest))
    assert load_verified_report_manifest(tmp_path)["freeze_id"] == FREEZE_ID
    report.write_text("changed")
    with pytest.raises(ValueError, match="hash differs"):
        load_verified_report_manifest(tmp_path)


def test_generate_reports_hashes_all_synthetic_outputs(tmp_path, monkeypatch):
    from credit_risk import report, report_plots

    oot_dir = tmp_path / "data/processed/oot_validation" / OOT_RUN
    oot_dir.mkdir(parents=True)
    (oot_dir / "manifest.json").write_text("synthetic frozen manifest")
    monkeypatch.setattr(
        report,
        "load_report_data",
        lambda root: {"root": root, "oot_dir": oot_dir},
    )
    for name in (
        "validation_report",
        "risk_committee_report",
        "model_card",
        "methodology",
    ):
        monkeypatch.setattr(report, name, lambda data: "Synthetic-only report\n")

    def fake_figures(data, directory):
        directory.mkdir(parents=True)
        (directory / "plot.png").write_bytes(b"synthetic PNG fixture")
        return ["reports/figures/plot.png"]

    monkeypatch.setattr(report_plots, "make_figures", fake_figures)
    manifest = generate_reports(tmp_path)
    assert len(manifest["files_sha256"]) == 5
    assert (
        load_verified_report_manifest(tmp_path)["files_sha256"]
        == manifest["files_sha256"]
    )
    (tmp_path / "reports/figures/plot.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash differs"):
        load_verified_report_manifest(tmp_path)
