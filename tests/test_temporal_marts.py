"""Synthetic checks for the same SQL on approved development periods."""

from pathlib import Path

import pandas as pd
import pytest

from credit_risk.mart_validation import SERVICE_FIELDS
from credit_risk.temporal_marts import (
    audit_period_mart,
    build_oot_mart,
    build_period_mart,
    prepare_development_marts,
    research_predictors,
)

ROOT = Path(__file__).resolve().parents[1]


def test_validation_and_calibration_have_same_whitelisted_schema(
    tmp_path: Path,
) -> None:
    names = research_predictors(ROOT)
    source = pd.DataFrame({name: [1.0, 2.0, 3.0] for name in names[:19]})
    source["case_id"] = [1, 2, 3]
    source["date_decision"] = ["2020-06-01", "2020-08-01", "2020-09-01"]
    source["MONTH"] = ["2020-06", "2020-08", "2020-09"]
    source["WEEK_NUM"] = [72, 81, 86]
    source["target"] = [0, 1, 0]
    path = tmp_path / "synthetic.parquet"
    source.to_parquet(path, index=False)
    registry = pd.DataFrame(
        {"feature_name": names[:19], "research_status": ["research_eligible"] * 19}
    )
    derived = pd.DataFrame(
        {
            "feature_name": names[19:],
            "source_features": [names[1], names[9], names[9], names[6]],
            "implementation_status": ["implemented_experimental_train_only"] * 4,
        }
    )
    sql = ROOT / "sql/build_features.sql"
    validation = build_period_mart(
        path, sql, "Validation", names, registry, derived, expected_rows=1
    )
    calibration = build_period_mart(
        path, sql, "Calibration", names, registry, derived, expected_rows=1
    )
    assert (
        validation.columns.tolist()
        == calibration.columns.tolist()
        == SERVICE_FIELDS + names
    )
    assert validation.WEEK_NUM.tolist() == [72]
    assert calibration.WEEK_NUM.tolist() == [81]
    with pytest.raises(ValueError):
        build_period_mart(path, sql, "OOT", names, registry, derived, expected_rows=1)
    oot = build_oot_mart(path, sql, names, registry, derived, expected_rows=1)
    assert oot.columns.tolist() == SERVICE_FIELDS + names
    assert oot.WEEK_NUM.tolist() == [86]
    altered = validation.copy()
    altered.loc[0, names[0]] = 999.0
    with pytest.raises(AssertionError):
        audit_period_mart(altered, path, 72, 80, names)
    altered = validation.copy()
    altered.loc[0, "dpd_last12m_missing"] = 1
    with pytest.raises(AssertionError):
        audit_period_mart(altered, path, 72, 80, names)


def test_existing_development_mart_is_never_overwritten(tmp_path: Path) -> None:
    processed = tmp_path / "data/processed"
    processed.mkdir(parents=True)
    existing = processed / "feature_mart_validation.parquet"
    existing.write_bytes(b"user-file")
    with pytest.raises(FileExistsError):
        prepare_development_marts(tmp_path, tmp_path / "missing-source.parquet")
    assert existing.read_bytes() == b"user-file"
