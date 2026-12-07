"""Synthetic checks for Train isolation and EDA confidence intervals."""

import copy
import hashlib
import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from credit_risk.eda import load_approved_train, wilson_interval


@pytest.fixture
def synthetic_split(tmp_path):
    frame = pd.DataFrame(
        {
            "case_id": [1, 2, 3, 4, 5],
            "date_decision": [
                "2020-01-01",
                "2020-01-08",
                "2020-02-01",
                "2020-03-01",
                "2020-04-01",
            ],
            "MONTH": ["2020-01", "2020-01", "2020-02", "2020-03", "2020-04"],
            "WEEK_NUM": [50, 51, 72, 81, 86],
            "target": [0, 1, 1, 0, 1],
            "feature": [10, 20, 30, 40, 50],
        }
    )
    path = tmp_path / "sample.parquet"
    frame.to_parquet(path, index=False)
    source_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = {
        "source": "real",
        "final_approved": True,
        "split_status": "approved_for_retrospective_research",
        "source_sha256": source_sha256,
        "gap_weeks": 0,
        "gap_policy": "research_assumption_no_gap",
        "periods": [
            {
                "split": "Train",
                "first_week": 50,
                "last_week": 51,
                "first_date": "2020-01-01",
                "last_date": "2020-01-08",
                "weeks": 2,
                "applications": 2,
            },
            {
                "split": "Validation",
                "first_week": 72,
                "last_week": 72,
                "applications": 1,
            },
            {
                "split": "Calibration",
                "first_week": 81,
                "last_week": 81,
                "applications": 1,
            },
            {"split": "OOT", "first_week": 86, "last_week": 86, "applications": 1},
        ],
    }
    return path, source_sha256, metadata


def test_wilson_interval_known_cases_and_invalid_inputs() -> None:
    lower, upper = wilson_interval(0, 100)
    assert lower == 0
    assert upper == pytest.approx(0.03699, abs=1e-5)
    lower, upper = wilson_interval(50, 100)
    assert lower == pytest.approx(0.40383, abs=1e-5)
    assert upper == pytest.approx(0.59617, abs=1e-5)
    assert wilson_interval(100, 100)[1] == 1
    for bad_count, count in [(0, 0), (-1, 10), (11, 10)]:
        with pytest.raises(ValueError):
            wilson_interval(bad_count, count)


def test_loader_returns_only_train_rows(synthetic_split) -> None:
    path, source_sha256, metadata = synthetic_split
    connection = duckdb.connect()
    try:
        result = load_approved_train(connection, path, metadata, source_sha256)
    finally:
        connection.close()
    assert result["case_id"].tolist() == [1, 2]
    assert result["WEEK_NUM"].tolist() == [50, 51]
    assert result["feature"].tolist() == [10, 20]


@pytest.mark.parametrize(
    "change",
    [
        {"final_approved": False},
        {"split_status": "candidate_pending_user_review"},
        {"gap_weeks": 1},
        {"gap_policy": "gap_is_proven_safe"},
    ],
)
def test_loader_rejects_unapproved_policy(synthetic_split, change) -> None:
    path, source_sha256, original = synthetic_split
    metadata = copy.deepcopy(original)
    metadata.update(change)
    connection = duckdb.connect()
    try:
        with pytest.raises(ValueError):
            load_approved_train(connection, path, metadata, source_sha256)
    finally:
        connection.close()


def test_loader_rejects_wrong_hash_or_count(synthetic_split) -> None:
    path, source_sha256, original = synthetic_split
    connection = duckdb.connect()
    try:
        with pytest.raises(ValueError):
            load_approved_train(connection, path, original, "wrong hash")
        metadata = copy.deepcopy(original)
        metadata["periods"][0]["applications"] = 3
        with pytest.raises(ValueError):
            load_approved_train(connection, path, metadata, source_sha256)
    finally:
        connection.close()


def test_bivariate_groups_preserve_rows_and_bad_counts() -> None:
    notebook_path = Path(__file__).resolve().parents[1] / "notebooks/03_eda.ipynb"
    notebook = json.loads(notebook_path.read_text())
    source = "".join(notebook["cells"][18]["source"])
    frame = pd.DataFrame(
        {
            "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "amount": [1, 2, 3, 4, 5, 6, 7, 8, 9, None],
            "category": ["A", "A", "B", "B", "A", "B", "A", "B", None, None],
        }
    )
    namespace = {
        "pd": pd,
        "train_df": frame,
        "selected_categories": frame["category"].astype("string").fillna("<MISSING>"),
        "NUMERIC_FEATURE": "amount",
        "wilson_interval": wilson_interval,
        "display": lambda _: None,
    }
    exec(source, namespace)
    for report_name in ["category_bad_rates", "quantile_bad_rates"]:
        report = namespace[report_name]
        assert report["applications"].sum() == len(frame)
        assert report["bad_count"].sum() == frame["target"].sum()
        assert report["bad_rate"].between(0, 1).all()
    assert "<MISSING>" in namespace["quantile_bad_rates"]["quantile_group"].values
