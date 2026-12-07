"""Scenario-sensitive copy and diagnostic integrity without private inputs."""

import pytest
import yaml

from credit_risk.compute import sha256_file
from credit_risk.dashboard_ui import (
    ci_message,
    drift_message,
    oe_message,
    risk_message,
    verified_diagnostics,
)
from credit_risk.report import report_conclusions


@pytest.mark.parametrize("met,needle", [(True, "соблюдён"), (False, "нарушен")])
def test_risk_copy_changes_with_input(met, needle):
    assert needle in risk_message(met)


def test_oe_ci_and_drift_copy_both_directions():
    assert "ниже" in oe_message(1.2)
    assert "выше" in oe_message(0.8)
    assert "включает" in ci_message(-0.1, 0.2)
    assert "не включает" in ci_message(0.1, 0.2)
    assert all(drift_message(s) for s in ("Green", "Amber", "Red"))


def test_diagnostic_manifest_rejects_modified_file(tmp_path):
    names = [
        "dist/task024/scorecard_integrity.json",
        "dist/task024/calibration_diagnostics.json",
        "dist/task024/synthetic_profiles.json",
        "dist/task025/manifest.json",
    ]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    anchors = {name: sha256_file(tmp_path / name) for name in names}
    config = tmp_path / "configs/dashboard_aux_v1.yaml"
    config.parent.mkdir()
    config.write_text(yaml.safe_dump(anchors))
    (tmp_path / names[0]).write_text("changed")
    with pytest.raises(ValueError, match="Изменён диагностический артефакт"):
        verified_diagnostics(tmp_path, {"freeze_id": "synthetic"})


def test_report_claims_follow_opposite_scenarios():
    data = {
        "models": {
            m: {"calibrated_metrics": {"gini": g}}
            for m, g in (("M04", 0.4), ("M05", 0.5), ("M07", 0.51))
        },
        "bootstrap": {"pairs": {"M05_minus_M07": {"ci_low": -0.1, "ci_high": 0.1}}},
        "policies": {
            "base_policies": {
                "M04": {"risk_appetite_met": False},
                "M05": {"risk_appetite_met": True},
            }
        },
        "monitoring": {"factors": [{"feature": "days180_256L", "status": "Amber"}]},
    }
    first = report_conclusions(data)
    assert "higher" in first["ranking"] and "contains zero" in first["ci"]
    assert "M04" in first["policy"] and "Investigate" in first["drift"]
    data["models"]["M05"]["calibrated_metrics"]["gini"] = 0.3
    data["bootstrap"]["pairs"]["M05_minus_M07"]["ci_low"] = 0.01
    data["policies"]["base_policies"]["M04"]["risk_appetite_met"] = True
    data["monitoring"]["factors"][0]["status"] = "Green"
    second = report_conclusions(data)
    assert "do not both" in second["ranking"] and "excludes zero" in second["ci"]
    assert "All frozen" in second["policy"] and "No non-Green" in second["drift"]
