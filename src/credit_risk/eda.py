"""Small checks shared by the Train-only exploratory notebook and tests."""

from math import sqrt
from pathlib import Path

import duckdb
import pandas as pd

TRAIN_SQL = "SELECT * FROM read_parquet(?) WHERE WEEK_NUM BETWEEN ? AND ?"


def wilson_interval(bad_count: int, count: int) -> tuple[float, float]:
    """Return the two-sided 95% Wilson interval for a binary bad rate."""
    if count <= 0 or bad_count < 0 or bad_count > count:
        raise ValueError("Require 0 <= bad_count <= count and count > 0")
    z = 1.959963984540054
    proportion = bad_count / count
    denominator = 1 + z**2 / count
    center = (proportion + z**2 / (2 * count)) / denominator
    half_width = (
        z
        * sqrt(proportion * (1 - proportion) / count + z**2 / (4 * count**2))
        / denominator
    )
    lower = 0.0 if bad_count == 0 else max(0.0, center - half_width)
    upper = 1.0 if bad_count == count else min(1.0, center + half_width)
    return lower, upper


def load_approved_train(
    connection: duckdb.DuckDBPyConnection,
    parquet_path: Path,
    metadata: dict,
    source_sha256: str,
) -> pd.DataFrame:
    """Return only approved Train weeks and reject inconsistent split metadata."""
    if (
        metadata.get("source") != "real"
        or metadata.get("final_approved") is not True
        or metadata.get("split_status") != "approved_for_retrospective_research"
        or metadata.get("source_sha256") != source_sha256
    ):
        raise ValueError("Real Train split approval or source SHA-256 is missing")
    if (
        metadata.get("gap_weeks") != 0
        or metadata.get("gap_policy") != "research_assumption_no_gap"
    ):
        raise ValueError("This notebook expects the approved zero-gap experiment")

    periods = metadata.get("periods", [])
    if [period.get("split") for period in periods] != [
        "Train",
        "Validation",
        "Calibration",
        "OOT",
    ]:
        raise ValueError("Expected the four approved split periods in order")
    for period in periods:
        if period["first_week"] > period["last_week"] or period["applications"] <= 0:
            raise ValueError("Invalid period range or row count")
    if any(
        periods[index]["last_week"] >= periods[index + 1]["first_week"]
        for index in range(3)
    ):
        raise ValueError("Split week ranges overlap or are unordered")

    train = periods[0]
    frame = connection.execute(
        TRAIN_SQL,
        [str(parquet_path), train["first_week"], train["last_week"]],
    ).df()
    required = {"case_id", "date_decision", "WEEK_NUM", "target"}
    if not required.issubset(frame.columns):
        raise ValueError("Train data is missing required columns")
    if (
        len(frame) != train["applications"]
        or not frame["WEEK_NUM"].between(train["first_week"], train["last_week"]).all()
        or frame["WEEK_NUM"].nunique() != train["weeks"]
        or frame["case_id"].isna().any()
        or not frame["case_id"].is_unique
        or frame["target"].isna().any()
        or not frame["target"].isin([0, 1]).all()
    ):
        raise ValueError("Loaded rows violate the approved Train invariants")
    decision_dates = pd.to_datetime(frame["date_decision"], errors="coerce")
    if (
        decision_dates.isna().any()
        or decision_dates.min() != pd.Timestamp(train["first_date"])
        or decision_dates.max() != pd.Timestamp(train["last_date"])
    ):
        raise ValueError("Loaded Train date range differs from metadata")
    return frame
