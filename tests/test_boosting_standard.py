"""Small native checkpoint and resource guard checks."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk import boosting_standard


def test_standard_ram_preflight_before_mart_read(monkeypatch) -> None:
    monkeypatch.setattr(
        boosting_standard,
        "hardware_snapshot",
        lambda root: {
            "ram_available_bytes": int(3.9 * 1024**3),
            "disk_free_bytes": 2 * 1024**3,
        },
    )
    monkeypatch.setattr(
        boosting_standard,
        "_input_marts",
        lambda *args: pytest.fail("Marts read below RAM threshold"),
    )
    with pytest.raises(RuntimeError, match="got 3.900"):
        boosting_standard.run_boosting_standard(
            Path(__file__).resolve().parents[1], model_id="M05"
        )


@pytest.mark.parametrize("model_id", ["M05", "M07"])
def test_native_trial_checkpoint_resume_and_schema(tmp_path, model_id) -> None:
    rng = np.random.default_rng(42)
    values = rng.normal(size=(120, 3))
    x = pd.DataFrame(values, columns=["amount", "dpd", "flag"])
    x.loc[::7, "dpd"] = np.nan
    x.loc[::11, "flag"] = -1
    y = pd.Series((x["amount"] + rng.normal(size=len(x)) > 0).astype(int))
    train, validation = x.iloc[:80].copy(), x.iloc[80:].copy()
    y_train, y_validation = y.iloc[:80].copy(), y.iloc[80:].copy()
    args = (
        tmp_path,
        "synthetic",
        model_id,
        list(x.columns),
        train,
        y_train,
        pd.Series([50] * len(train)),
        validation,
        y_validation,
        pd.Series([72] * len(validation)),
        {"max_trees": 20, "max_depth": 2, "early_stopping_rounds": 4},
    )
    assert boosting_standard._trial(*args) == "completed"
    result = json.loads((tmp_path / f"{model_id}.json").read_text())
    assert result["early_stopping"]["effective_trees"] <= 20
    assert result["output_feature_names"] == list(x.columns)
    assert boosting_standard._trial(*args) == "resumed"
    assert boosting_standard._complete(tmp_path, model_id, "synthetic")
