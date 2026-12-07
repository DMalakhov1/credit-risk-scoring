"""Prepare approved development-period marts with the existing SQL projection."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow.parquet as pq
import yaml

from .compute import atomic_json, sha256_file
from .features import log1p_nonnegative, minus_one_indicator, missing_indicator
from .mart_validation import SERVICE_FIELDS, prepare_research_inputs

DEVELOPMENT_PERIODS = {"Validation": (72, 80, 80614), "Calibration": (81, 85, 45400)}


def research_predictors(project_root: Path) -> list[str]:
    config = yaml.safe_load(
        (project_root / "configs/research_features.yaml").read_text(encoding="utf-8")
    )
    names = config["predictors"]
    if len(names) != 23 or len(set(names)) != 23 or set(names) & set(SERVICE_FIELDS):
        raise ValueError("Research predictor whitelist must contain 23 unique X fields")
    return names


def validate_split_metadata(path: Path, source_hash: str) -> None:
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if (
        metadata.get("source") != "real"
        or metadata.get("final_approved") is not True
        or metadata.get("source_sha256") != source_hash
        or metadata.get("gap_weeks") != 0
    ):
        raise ValueError("Source or approved temporal split metadata mismatch")
    expected = [
        ("Train", 50, 71, 310689),
        ("Validation", 72, 80, 80614),
        ("Calibration", 81, 85, 45400),
        ("OOT", 86, 91, 85893),
    ]
    actual = [
        (p["split"], p["first_week"], p["last_week"], p["applications"])
        for p in metadata["periods"]
    ]
    if actual != expected:
        raise ValueError("Temporal boundaries differ from the approved split")


def build_period_mart(
    source_path: Path,
    sql_path: Path,
    period: str,
    predictor_names: list[str],
    registry: pd.DataFrame,
    derived_spec: pd.DataFrame,
    *,
    expected_rows: int | None = None,
) -> pd.DataFrame:
    if period not in DEVELOPMENT_PERIODS:
        raise ValueError("Only Validation and Calibration may be prepared here")
    first_week, last_week, fixed_rows = DEVELOPMENT_PERIODS[period]
    rows = fixed_rows if expected_rows is None else expected_rows
    sql = sql_path.read_text(encoding="utf-8")
    with duckdb.connect() as connection:
        mart = connection.execute(sql, [str(source_path), first_week, last_week]).df()
    prepare_research_inputs(
        mart,
        predictor_names,
        registry,
        derived_spec,
        first_week=first_week,
        last_week=last_week,
        expected_rows=rows,
    )
    audit_period_mart(mart, source_path, first_week, last_week, predictor_names)
    return mart


def audit_period_mart(
    mart: pd.DataFrame,
    source_path: Path,
    first_week: int,
    last_week: int,
    predictor_names: list[str],
) -> None:
    """Check raw values/NULL and four deterministic factors without fitting."""
    raw_names = predictor_names[:19]
    columns = ", ".join(["case_id", *raw_names])
    with duckdb.connect() as connection:
        source = connection.execute(
            f"SELECT {columns} FROM read_parquet(?) "
            "WHERE WEEK_NUM BETWEEN ? AND ? ORDER BY case_id",
            [str(source_path), first_week, last_week],
        ).df()
    if source.case_id.tolist() != mart.case_id.tolist():
        raise ValueError("Source and mart case_id order differ")
    for name in raw_names:
        pd.testing.assert_series_equal(
            mart[name], source[name], check_dtype=False, check_names=False
        )
    expected = {
        "dpd_last12m_missing": missing_indicator(mart["maxdpdlast12m_727P"]),
        "dpd_last1m_missing": missing_indicator(mart["maxdbddpdlast1m_3658939P"]),
        "dpd_last1m_minus_one": minus_one_indicator(mart["maxdbddpdlast1m_3658939P"]),
        "log1p_requested_amount": log1p_nonnegative(mart["credamount_770A"]),
    }
    for name, calculated in expected.items():
        pd.testing.assert_series_equal(
            mart[name], calculated, check_dtype=False, check_names=False, rtol=1e-12
        )


def build_oot_mart(
    source_path: Path,
    sql_path: Path,
    predictor_names: list[str],
    registry: pd.DataFrame,
    derived_spec: pd.DataFrame,
    *,
    expected_rows: int = 85893,
) -> pd.DataFrame:
    """Use the approved projection for the independently opened OOT period."""
    with duckdb.connect() as connection:
        mart = connection.execute(
            sql_path.read_text(encoding="utf-8"), [str(source_path), 86, 91]
        ).df()
    prepare_research_inputs(
        mart,
        predictor_names,
        registry,
        derived_spec,
        first_week=86,
        last_week=91,
        expected_rows=expected_rows,
    )
    audit_period_mart(mart, source_path, 86, 91, predictor_names)
    return mart


def prepare_development_marts(project_root: Path, source_path: Path) -> dict:
    """Write new local Validation/Calibration marts; never touch OOT or overwrite."""
    root = project_root / "data/processed"
    outputs = {
        period: root / f"feature_mart_{period.lower()}.parquet"
        for period in DEVELOPMENT_PERIODS
    }
    if any(path.exists() for path in outputs.values()):
        raise FileExistsError("A development mart already exists; inspect it first")
    source_hash = sha256_file(source_path)
    validate_split_metadata(root / "temporal_split_real.json", source_hash)
    names = research_predictors(project_root)
    registry = pd.read_csv(root / "04_feature_registry.csv")
    derived = pd.read_csv(root / "04_derived_feature_spec.csv")
    candidate = pd.read_csv(root / "04_research_candidate_list.csv")
    if candidate.feature_name.tolist() != names:
        raise ValueError("Whitelist and approved candidate order differ")
    train_columns = pq.read_schema(root / "feature_mart_train.parquet").names
    if train_columns != SERVICE_FIELDS + names:
        raise ValueError("Train mart schema differs from approved whitelist")

    summary = {"source_sha256": source_hash, "periods": {}}
    for period, path in outputs.items():
        mart = build_period_mart(
            source_path,
            project_root / "sql/build_features.sql",
            period,
            names,
            registry,
            derived,
        )
        if mart.columns.tolist() != train_columns:
            raise ValueError("Development mart schema differs from Train")
        # Exclusive creation preserves any user-provided data if a race occurs.
        with path.open("xb") as target:
            mart.to_parquet(target, index=False)
        summary["periods"][period] = {
            "weeks": list(DEVELOPMENT_PERIODS[period][:2]),
            "rows": len(mart),
            "sha256": sha256_file(path),
        }
    atomic_json(root / "development_marts_metadata.json", summary)
    return summary


def prepare_oot_mart(project_root: Path, source_path: Path) -> dict:
    """Materialize approved OOT once with the same SQL and source-value audit."""
    root = project_root / "data/processed"
    output = root / "feature_mart_oot.parquet"
    metadata_path = root / "oot_mart_metadata.json"
    source_hash = sha256_file(source_path)
    validate_split_metadata(root / "temporal_split_real.json", source_hash)
    names = research_predictors(project_root)
    registry = pd.read_csv(root / "04_feature_registry.csv")
    derived = pd.read_csv(root / "04_derived_feature_spec.csv")
    candidate = pd.read_csv(root / "04_research_candidate_list.csv")
    if candidate.feature_name.tolist() != names:
        raise ValueError("Whitelist and approved candidate order differ")
    train_columns = pq.read_schema(root / "feature_mart_train.parquet").names
    if train_columns != SERVICE_FIELDS + names:
        raise ValueError("Train mart schema differs from approved whitelist")
    sql_path = project_root / "sql/build_features.sql"
    if output.exists():
        if not metadata_path.exists():
            raise ValueError("OOT mart exists without provenance metadata")
        stored = json.loads(metadata_path.read_text())
        if (
            stored.get("source_sha256") != source_hash
            or stored.get("sql_sha256") != sha256_file(sql_path)
            or stored.get("whitelist_sha256")
            != sha256_file(project_root / "configs/research_features.yaml")
            or stored.get("mart_sha256") != sha256_file(output)
        ):
            raise ValueError("Existing OOT mart provenance differs")
        mart = pd.read_parquet(output)
    else:
        mart = build_oot_mart(source_path, sql_path, names, registry, derived)
    prepare_research_inputs(
        mart, names, registry, derived, first_week=86, last_week=91, expected_rows=85893
    )
    if mart.columns.tolist() != train_columns:
        raise ValueError("OOT mart schema differs from Train")
    audit_period_mart(mart, source_path, 86, 91, names)
    oot_ids = set(mart.case_id)
    for period in ("train", "validation", "calibration"):
        development_ids = set(
            pd.read_parquet(
                root / f"feature_mart_{period}.parquet", columns=["case_id"]
            )["case_id"]
        )
        if oot_ids & development_ids:
            raise ValueError(f"OOT case_id overlaps {period}")
    if not output.exists():
        with output.open("xb") as target:
            mart.to_parquet(target, index=False)
    summary = {
        "source_sha256": source_hash,
        "sql_sha256": sha256_file(sql_path),
        "whitelist_sha256": sha256_file(
            project_root / "configs/research_features.yaml"
        ),
        "mart_sha256": sha256_file(output),
        "rows": len(mart),
        "weeks": [86, 91],
        "bad": int(mart.target.sum()),
        "good": int(len(mart) - mart.target.sum()),
        "overlap_with_development": 0,
    }
    if metadata_path.exists():
        if json.loads(metadata_path.read_text()) != summary:
            raise ValueError("OOT mart metadata differs")
    else:
        atomic_json(metadata_path, summary)
    return summary
