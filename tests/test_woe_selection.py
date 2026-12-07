"""Selection uses only Train WoE and records exact duplicate lineage."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline

pytest.importorskip("optbinning")

from credit_risk import p3_standard
from credit_risk.baselines import NumericSchemaGuard
from credit_risk.p3 import P3OptimalWoE, TimedLogisticRegression
from credit_risk.woe_selection import (
    TrainWoESelector,
    train_woe_diagnostics,
    vif_by_feature,
)


def test_selector_duplicates_constants_vif_clone_and_serialization(tmp_path) -> None:
    x = pd.DataFrame(
        {
            "woe__amount": [0.0, 1, 2, 0, 1, 2, 0, 1],
            "woe__logamount": [0.0, 1, 2, 0, 1, 2, 0, 1],
            "woe__dpd": [0.0, 1, 0, 1, 0, 1, 1, 0],
            "woe__constant": [3.0] * 8,
        }
    )
    names = tuple(x.columns)
    selector = TrainWoESelector(names)
    assert clone(selector).get_params() == selector.get_params()
    fitted = selector.fit(x)
    assert fitted.selected_names_ == ("woe__amount", "woe__dpd")
    assert fitted.excluded_["woe__logamount"] == {
        "reason": "exact_duplicate_train_woe",
        "retained": "woe__amount",
    }
    assert fitted.excluded_["woe__constant"]["reason"] == "constant_train_woe"
    assert vif_by_feature(x)["woe__amount"] == float("inf")
    assert np.isfinite(list(vif_by_feature(fitted.transform(x)).values())).all()
    changed = x.iloc[:2].copy()
    changed["woe__logamount"] = 999
    assert fitted.transform(changed).columns.tolist() == list(fitted.selected_names_)
    assert fitted.selected_names_ == ("woe__amount", "woe__dpd")
    with pytest.raises(ValueError):
        fitted.transform(changed[list(names[::-1])])
    path = tmp_path / "selector.joblib"
    joblib.dump(fitted, path)
    pd.testing.assert_frame_equal(joblib.load(path).transform(x), fitted.transform(x))
    assert clone(selector).fit(x).excluded_ == fitted.excluded_
    diagnostics = train_woe_diagnostics(
        x, pd.Series([50] * 4 + [51] * 4), {name: 0.1 for name in names}
    )
    assert diagnostics["vif"]["woe__amount"] == "inf"
    assert len(diagnostics["week_counts"]) == 2


def test_m03_m04_share_train_fitted_woe_and_lineage() -> None:
    x = pd.DataFrame(
        {
            "amount": np.arange(20, dtype=float),
            "logamount": np.arange(20, dtype=float),
            "dpd": [0.0, 1.0] * 10,
        }
    )
    y = np.array([0] * 7 + [1] * 3 + [0] * 3 + [1] * 7)
    names = tuple(x.columns)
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
        "special_minus_one": (),
    }
    shared = [
        ("schema", NumericSchemaGuard(names)),
        ("binning", P3OptimalWoE(names, config)),
    ]
    m03 = Pipeline([*shared, ("classifier", TimedLogisticRegression(max_iter=1000))])
    m04 = Pipeline(
        [
            ("schema", NumericSchemaGuard(names)),
            ("binning", P3OptimalWoE(names, config)),
            ("selection", TrainWoESelector(tuple(f"woe__{n}" for n in names))),
            ("classifier", TimedLogisticRegression(max_iter=1000)),
        ]
    )
    m03.fit(x, y)
    m04.fit(x, y)
    left = m03.named_steps["binning"].transform(x)
    right = m04.named_steps["binning"].transform(x)
    pd.testing.assert_frame_equal(left, right)
    assert (
        m04.named_steps["selection"].excluded_["woe__logamount"]["retained"]
        == "woe__amount"
    )
    assert m04.named_steps["binning"].lineage_["woe__amount"]["source"] == "amount"
    assert m04.named_steps["classifier"].classes_.tolist() == [0, 1]


def test_standard_preflight_blocks_before_mart_read(monkeypatch) -> None:
    monkeypatch.setattr(
        p3_standard,
        "hardware_snapshot",
        lambda root: {
            "ram_available_bytes": int(3.9 * 1024**3),
            "disk_free_bytes": 2 * 1024**3,
        },
    )
    monkeypatch.setattr(
        p3_standard,
        "_input_marts",
        lambda *args: pytest.fail("Marts must not be read below RAM threshold"),
    )
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    with pytest.raises(RuntimeError, match="got 3.900"):
        p3_standard.run_p3_standard(root, stage="m03")
