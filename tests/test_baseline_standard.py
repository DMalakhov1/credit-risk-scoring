"""Synthetic STANDARD diagnostics and preflight checks without real data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk.baseline_fast import _trial, run_baseline
from credit_risk.compute import load_profile, sha256_file
from test_baselines import NAMES, P2, input_frame

ROOT = Path(__file__).resolve().parents[1]


def test_standard_ram_preflight_rejects_before_mart_read(monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("Marts must not be read below STANDARD RAM threshold")

    monkeypatch.setattr("credit_risk.baseline_fast._input_marts", forbidden)
    monkeypatch.setattr(
        "credit_risk.baseline_fast.hardware_snapshot",
        lambda root: {
            "ram_available_bytes": 4 * 1024**3 - 1,
            "disk_free_bytes": 20 * 1024**3,
        },
    )
    with pytest.raises(RuntimeError, match="STANDARD preflight"):
        run_baseline(ROOT, depth="STANDARD", mode="research")
    assert (
        load_profile(ROOT / "configs/compute/profiles.yaml", "STANDARD")[
            "logistic_max_iter"
        ]
        == 1000
    )
    with pytest.raises(ValueError, match="Only FAST and STANDARD"):
        run_baseline(ROOT, depth="FULL", mode="research")


@pytest.mark.parametrize("model_id", ["M00", "M01", "M02"])
def test_standard_trial_saves_train_validation_predictions_and_resume(
    tmp_path: Path, model_id: str
) -> None:
    x = input_frame()
    y = pd.Series([0, 1] * 6)
    train_week = pd.Series([50] * 12)
    validation_week = pd.Series([72] * 6 + [73] * 6)
    args = (
        model_id,
        x,
        y,
        x,
        y,
        train_week,
        validation_week,
        NAMES,
        P2,
        1000,
        42,
        2,
        tmp_path,
        "run",
        "STANDARD",
    )
    assert _trial(*args)["status"] == "completed"
    result = json.loads((tmp_path / f"{model_id}.json").read_text())
    assert result["depth"] == "STANDARD"
    assert result["train_metrics"]["rows"] == result["validation"]["rows"] == 12
    assert len(result["weekly_validation"]) == 2
    assert result["probability_distribution"]["train"]["mean"] == pytest.approx(
        result["train_metrics"]["mean_pd"]
    )
    assert result["probability_distribution"]["validation"]["mean"] == pytest.approx(
        result["validation"]["mean_pd"]
    )
    for split in ("train", "validation"):
        path = tmp_path / f"{model_id}.{split}_predictions.parquet"
        assert sha256_file(path) == result["prediction_sha256"][split]
        frame = pd.read_parquet(path)
        assert frame.columns.tolist() == [
            "row_index",
            "WEEK_NUM",
            "target",
            "probability_bad",
        ]
        assert frame.row_index.tolist() == list(range(12))
        assert np.isfinite(frame.probability_bad).all()
    assert _trial(*args)["status"] == "resumed"
    if model_id == "M02":
        assert result["p2_indicator_correlations"]["note"] == (
            "Train-only diagnostic; no feature selection"
        )


def test_notebook_is_output_free_and_does_not_start_training() -> None:
    notebook = json.loads(
        (ROOT / "notebooks/05_logistic_baseline.ipynb").read_text(encoding="utf-8")
    )
    headings = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    assert all(f"## {number}." in headings for number in range(1, 13))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, "05_logistic_baseline.ipynb", "exec")
            assert cell["outputs"] == [] and cell["execution_count"] is None
            assert "run_baseline(" not in source and ".fit(" not in source
