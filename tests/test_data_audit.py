"""Critical invariants for the interactive data audit."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.data_audit import core_integrity_issues, temporal_integrity_issues

PUBLISHED_COLUMNS = set(
    """case_id date_decision MONTH WEEK_NUM target
    maxdpdfrom6mto36m_3546853P maxdpdlast12m_727P maxdpdlast24m_143P
    maxdpdlast3m_392P maxdpdlast6m_474P numinstls_657L numinstlsallpaid_934L
    pctinstlsallpaidlat10d_839L totalsettled_863A totaldebt_9A currdebt_22A
    credamount_770A mobilephncnt_593L homephncnt_628L numactivecreds_622L
    applicationcnt_361L applications30d_658L applicationscnt_1086L
    applicationscnt_464L applicationscnt_629L avgdbddpdlast24m_3658932P
    amtinstpaidbefduel24m_4187115A maxdbddpdlast1m_3658939P
    maxdbddpdtollast12m_3658940P maxdbddpdtollast6m_4187119P
    numinstpaidlate1d_3546852L numberofqueries_373L days120_123L
    days180_256L days30_165L days90_310L days360_512L sex_738L
    education_927M incometype_1044T familystate_447L empl_employedtotal_800L
    language1_981M mainoccupationinc_384A age maritalst_385M
    requesttype_4525192L description_5085714M""".split()
)


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "case_id": [1, 2],
            "date_decision": ["2023-01-03", "2023-02-07"],
            "MONTH": ["2023-01", "2023-02"],
            "WEEK_NUM": [1, 6],
            "target": [0, 1],
        }
    )


def test_valid_synthetic_frame_has_no_integrity_issues() -> None:
    frame = sample_frame()
    assert core_integrity_issues(frame) == []
    assert temporal_integrity_issues(frame) == []


def test_week_numbers_are_cohort_labels_not_iso_calendar_weeks() -> None:
    frame = sample_frame()
    frame["WEEK_NUM"] = [50, 55]
    assert temporal_integrity_issues(frame) == []


def test_adjacent_cohorts_on_same_date_fail_strict_chronology() -> None:
    frame = sample_frame()
    frame.loc[1, "date_decision"] = frame.loc[0, "date_decision"]
    frame.loc[1, "MONTH"] = frame.loc[0, "MONTH"]
    assert "Non-chronological WEEK_NUM boundaries: 1" in temporal_integrity_issues(
        frame
    )


def test_reversed_week_dates_fail_strict_chronology() -> None:
    frame = sample_frame()
    frame["WEEK_NUM"] = [2, 1]
    assert "Non-chronological WEEK_NUM boundaries: 1" in temporal_integrity_issues(
        frame
    )


def test_missing_required_column_is_reported() -> None:
    assert "Missing required columns: target" in core_integrity_issues(
        sample_frame().drop(columns="target")
    )


def test_duplicate_and_null_keys_are_reported() -> None:
    frame = sample_frame()
    frame.loc[1, "case_id"] = 1
    assert "Duplicate case_id values: 1" in core_integrity_issues(frame)
    frame.loc[0, "case_id"] = None
    assert "Missing case_id values: 1" in core_integrity_issues(frame)


def test_target_null_and_nonbinary_are_reported() -> None:
    frame = sample_frame()
    frame.loc[0, "target"] = None
    frame.loc[1, "target"] = 2
    issues = core_integrity_issues(frame)
    assert "Missing target values: 1" in issues
    assert "Non-binary target values: 1" in issues


def test_temporal_errors_are_reported() -> None:
    frame = sample_frame()
    frame.loc[0, "date_decision"] = "bad-date"
    frame.loc[1, "MONTH"] = "2023-01"
    frame.loc[1, "WEEK_NUM"] = -1
    issues = temporal_integrity_issues(frame)
    assert "Invalid date_decision values: 1" in issues
    assert "MONTH/date_decision mismatches: 1" in issues
    assert "Invalid WEEK_NUM values: 1" in issues


def test_feature_dictionary_matches_published_schema() -> None:
    dictionary_path = (
        Path(__file__).resolve().parents[1] / "configs/feature_dictionary.csv"
    )
    with dictionary_path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))

    names = [row["feature_name"] for row in rows]
    assert len(rows) == len(set(names)) == len(PUBLISHED_COLUMNS) == 48
    assert set(names) == PUBLISHED_COLUMNS
    assert all(row["eligibility"] in {"eligible", "review", "exclude"} for row in rows)
    assert all(row["source_reference"] for row in rows)
    assert all(row["availability_at_decision"] for row in rows)
    by_name = {row["feature_name"]: row for row in rows}
    assert by_name["target"]["eligibility"] == "exclude"
    assert by_name["sex_738L"]["eligibility"] == "exclude"
    assert "Sensitive" in by_name["sex_738L"]["notes"]
    assert by_name["age"]["leakage_risk"] == "high"


def test_real_audit_summary_reports_schema_mismatch() -> None:
    notebook_path = (
        Path(__file__).resolve().parents[1] / "notebooks/01_data_audit.ipynb"
    )
    notebook = json.loads(notebook_path.read_text())
    source = "".join(notebook["cells"][21]["source"])
    namespace = {
        "pd": pd,
        "DATA_SOURCE": "real",
        "audit_df": pd.DataFrame(
            {
                "case_id": [1],
                "target": [0],
                "WEEK_NUM": [1],
                "date_decision": ["2020-01-01"],
                "a": [1],
            }
        ),
        "parsed_dates": pd.to_datetime(["2020-01-01"]),
        "numeric_report": pd.DataFrame(
            {"infinite_count": [0], "special_minus_999": [0]}
        ),
        "special_columns": ["special_minus_999"],
        "numeric_flags": pd.DataFrame(columns=["feature_name"]),
        "text_special_report": pd.DataFrame({"candidate_special_count": [0]}),
        "text_flags": pd.DataFrame(columns=["feature_name", "candidate_special_count"]),
        "core_issues": [],
        "temporal_issues": [],
        "all_missing_features": [],
        "constant_non_missing_features": [],
        "documented_names": {
            "case_id",
            "target",
            "WEEK_NUM",
            "date_decision",
            "a",
            "b",
        },
        "observed_names": {"case_id", "target", "WEEK_NUM", "date_decision", "a"},
        "display": lambda _: None,
    }
    exec(source, namespace)
    report = namespace["audit_summary"].set_index("metric")["value"]
    assert report["schema_missing_from_data"] == 1
    assert report["schema_undocumented_in_data"] == 0
    assert any("b" in issue for issue in namespace["audit_issues"])


def test_special_value_diagnostic_excludes_id_and_target() -> None:
    notebook_path = (
        Path(__file__).resolve().parents[1] / "notebooks/01_data_audit.ipynb"
    )
    notebook = json.loads(notebook_path.read_text())
    source = "".join(notebook["cells"][11]["source"])
    namespace = {
        "pd": pd,
        "np": np,
        "audit_df": pd.DataFrame(
            {
                "case_id": [999999, 1],
                "WEEK_NUM": [1, 1],
                "target": [0, 1],
                "dpd_feature": [-1, 0],
                "category": ["unknown", "ordinary"],
            }
        ),
        "page_start": 0,
        "page_stop": 20,
        "display": lambda _: None,
    }
    exec(source, namespace)
    report = namespace["numeric_report"]
    assert report["feature_name"].tolist() == ["dpd_feature"]
    assert report["special_minus_1"].sum() == 1
    assert report["special_999999"].sum() == 0
    assert namespace["text_special_report"]["candidate_special_count"].sum() == 1
