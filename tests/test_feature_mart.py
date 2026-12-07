"""Synthetic checks for the bounded DuckDB Train mart query."""

from pathlib import Path

import duckdb
import pandas as pd
import pytest

SQL_PATH = Path(__file__).resolve().parents[1] / "sql/build_features.sql"
RAW_FEATURES = [
    "maxdpdfrom6mto36m_3546853P",
    "maxdpdlast12m_727P",
    "maxdpdlast24m_143P",
    "maxdpdlast3m_392P",
    "maxdpdlast6m_474P",
    "numinstls_657L",
    "credamount_770A",
    "numactivecreds_622L",
    "avgdbddpdlast24m_3658932P",
    "maxdbddpdlast1m_3658939P",
    "maxdbddpdtollast12m_3658940P",
    "maxdbddpdtollast6m_4187119P",
    "numinstpaidlate1d_3546852L",
    "numberofqueries_373L",
    "days120_123L",
    "days180_256L",
    "days30_165L",
    "days90_310L",
    "mainoccupationinc_384A",
]
DERIVED_FEATURES = [
    "dpd_last12m_missing",
    "dpd_last1m_missing",
    "dpd_last1m_minus_one",
    "log1p_requested_amount",
]
METADATA_FIELDS = ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target"]


@pytest.fixture
def synthetic_parquet(tmp_path: Path) -> tuple[Path, pd.DataFrame]:
    rows = pd.DataFrame({name: [1.0] * 5 for name in RAW_FEATURES})
    rows["case_id"] = [3, 5, 1, 4, 2]
    rows["date_decision"] = [
        "2020-01-01",
        "2020-07-01",
        "2019-12-17",
        "2020-09-01",
        "2020-05-18",
    ]
    rows["MONTH"] = ["2020-01", "2020-07", "2019-12", "2020-09", "2020-05"]
    rows["WEEK_NUM"] = [50, 72, 50, 86, 71]
    rows["target"] = [0, 1, 0, 1, 1]
    rows["maxdpdlast12m_727P"] = [-1.0, 7.0, None, 9.0, 0.0]
    rows["maxdbddpdlast1m_3658939P"] = [-2.0, 5.0, -1.0, 6.0, None]
    rows["credamount_770A"] = [-2.0, 1000.0, 0.0, 2000.0, 99.0]
    path = tmp_path / "sample.parquet"
    rows.to_parquet(path, index=False)
    return path, rows


def test_sql_mart_train_only_shape_values_and_determinism(synthetic_parquet) -> None:
    path, source = synthetic_parquet
    sql = SQL_PATH.read_text(encoding="utf-8")
    connection = duckdb.connect()
    try:
        first = connection.execute(sql, [str(path), 50, 71]).df()
        again = connection.execute(sql, [str(path), 50, 71]).df()
    finally:
        connection.close()
    pd.testing.assert_frame_equal(first, again)
    assert first.shape == (3, 28)
    assert first.columns.tolist() == METADATA_FIELDS + RAW_FEATURES + DERIVED_FEATURES
    assert first.case_id.tolist() == [1, 2, 3]
    assert first.case_id.is_unique
    assert first.target.tolist() == [0, 1, 0]
    expected_source = source.set_index("case_id").loc[first.case_id]
    actual_source = first.set_index("case_id")
    for name in METADATA_FIELDS[1:] + RAW_FEATURES:
        pd.testing.assert_series_equal(
            actual_source[name], expected_source[name], check_dtype=False
        )
    assert first.dpd_last12m_missing.tolist() == [1, 0, 0]
    assert first.dpd_last1m_missing.tolist() == [0, 1, 0]
    assert first.dpd_last1m_minus_one.iloc[0] == 1
    assert pd.isna(first.dpd_last1m_minus_one.iloc[1])
    assert first.dpd_last1m_minus_one.iloc[2] == 0
    assert first.log1p_requested_amount.iloc[0] == 0.0
    assert first.log1p_requested_amount.iloc[1] == pytest.approx(4.605170186)
    assert pd.isna(first.log1p_requested_amount.iloc[2])


def test_same_sql_applies_to_another_synthetic_train_batch(
    synthetic_parquet, tmp_path
) -> None:
    _, source = synthetic_parquet
    changed = source.loc[source.WEEK_NUM.between(50, 71)].copy()
    changed["credamount_770A"] = [0.0, 0.0, 0.0]
    changed["maxdbddpdlast1m_3658939P"] = [-1.0, -1.0, -1.0]
    path = tmp_path / "another_train.parquet"
    changed.to_parquet(path, index=False)
    sql = SQL_PATH.read_text(encoding="utf-8")
    connection = duckdb.connect()
    try:
        result = connection.execute(sql, [str(path), 50, 71]).df()
    finally:
        connection.close()
    assert result.shape == (3, 28)
    assert result.log1p_requested_amount.tolist() == [0.0, 0.0, 0.0]
    assert result.dpd_last1m_minus_one.tolist() == [1, 1, 1]
