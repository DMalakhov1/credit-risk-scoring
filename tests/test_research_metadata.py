"""Synthetic configuration and metadata rebuild checks."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from credit_risk.compute import sha256_file
from credit_risk.mart_validation import SERVICE_FIELDS
from credit_risk.research_metadata import (
    approved_names,
    build_metadata,
    load_research_run,
    rebuild_metadata,
    validate_research_mart,
)


def _write(root: Path, name: str, content: str) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _fixture(root: Path, rows: int = 3, first_week: int = 10) -> Path:
    periods = {
        "Train": {"first_week": first_week, "last_week": first_week + 1, "rows": rows},
        "Validation": {
            "first_week": first_week + 2,
            "last_week": first_week + 2,
            "rows": 1,
        },
        "Calibration": {
            "first_week": first_week + 3,
            "last_week": first_week + 3,
            "rows": 1,
        },
        "OOT": {"first_week": first_week + 4, "last_week": first_week + 4, "rows": 1},
    }
    weeks = (
        [first_week] * (rows - 1)
        + [first_week + 1]
        + [first_week + 2, first_week + 3, first_week + 4]
    )
    values = [1.0, None, *([2.0] * (rows - 2)), 3.0, 4.0, 5.0]
    frame = pd.DataFrame(
        {
            "case_id": range(1, rows + 4),
            "date_decision": ["2020-01-01"] * (rows + 3),
            "MONTH": ["2020-01"] * (rows + 3),
            "WEEK_NUM": weeks,
            "target": [0, 1] + [0] * (rows + 1),
            "p": values,
        }
    )
    source = root / "source.parquet"
    frame.to_parquet(source, index=False)
    source_hash = sha256_file(source)
    split = {
        "source": "real",
        "final_approved": True,
        "split_status": "approved_for_retrospective_research",
        "source_sha256": source_hash,
        "gap_weeks": 0,
        "gap_policy": "research_assumption_no_gap",
        "periods": [
            {
                "split": name,
                **period,
                "applications": period["rows"],
                "weeks": period["last_week"] - period["first_week"] + 1,
                "first_date": "2020-01-01",
                "last_date": "2020-01-01",
            }
            for name, period in periods.items()
        ],
    }
    split_path = _write(root, "split.json", json.dumps(split))
    dictionary = pd.DataFrame(
        [
            {
                "feature_name": "p",
                "feature_group": "profile",
                "notes": "",
                "source_table": "unknown",
                "availability_at_decision": "unknown",
            }
        ]
    )
    dictionary_path = root / "dictionary.csv"
    dictionary.to_csv(dictionary_path, index=False)
    whitelist = _write(
        root, "whitelist.yaml", yaml.safe_dump({"predictors": ["p", "p_missing"]})
    )
    decisions = {
        "schema_version": "research-metadata-1",
        "profile_rules": {"correlation_min_periods": 2, "strong_pair_threshold": 0.8},
        "assessments": {
            "p": {
                "status": "review",
                "reason": "unknown timing",
                "research_status": "research_eligible",
                "research_reason": "synthetic decision",
            }
        },
        "derived_features": [
            {
                "feature_name": "p_missing",
                "source_features": "p",
                "mathematical_formula": "1[isna(p)]",
                "leakage_risk": "unknown",
                "implementation_status": "implemented_experimental_train_only",
            }
        ],
    }
    decision_path = _write(root, "decisions.yaml", yaml.safe_dump(decisions))
    sql = _write(
        root,
        "build.sql",
        "SELECT case_id, date_decision, MONTH, WEEK_NUM, target, p, "
        "CASE WHEN p IS NULL THEN 1 ELSE 0 END AS p_missing "
        "FROM read_parquet(?) WHERE WEEK_NUM BETWEEN ? AND ? ORDER BY case_id",
    )
    config = {
        "schema_version": "research-run-1",
        "scope": "synthetic",
        "output_path": "out",
    }
    for label, path in {
        "source": source,
        "split": split_path,
        "dictionary": dictionary_path,
        "whitelist": whitelist,
        "decisions": decision_path,
        "sql": sql,
    }.items():
        config[f"{label}_path"] = path.name
        if label != "source":
            config[f"{label}_sha256"] = sha256_file(path)
    return _write(root, "run.yaml", yaml.safe_dump(config, sort_keys=False))


@pytest.mark.parametrize("rows,week", [(3, 10), (5, 40)])
def test_rebuild_uses_trusted_synthetic_sizes_and_windows(tmp_path, rows, week):
    path = _fixture(tmp_path, rows, week)
    config = load_research_run(path, tmp_path)
    first = rebuild_metadata(config)
    second = rebuild_metadata(config)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])
    assert first["candidates"].feature_name.tolist() == ["p", "p_missing"]
    assert first["lineage"].source_features.tolist() == ["p", "p"]
    mart = pd.DataFrame(
        {
            "case_id": range(rows),
            "date_decision": ["2020-01-01"] * rows,
            "MONTH": ["2020-01"] * rows,
            "WEEK_NUM": [week] * rows,
            "target": [0] * rows,
            "p": [1.0] * rows,
            "p_missing": [0] * rows,
        }
    )
    assert mart.columns.tolist() == SERVICE_FIELDS + approved_names(config)
    validate_research_mart(
        mart, config, first["registry"], first["derived_spec"], "Train"
    )
    with pytest.raises(ValueError, match="row|key|time|target"):
        validate_research_mart(
            mart.iloc[:-1], config, first["registry"], first["derived_spec"], "Train"
        )


def test_config_rejects_missing_hash_overlap_and_mutation(tmp_path):
    path = _fixture(tmp_path)
    raw = yaml.safe_load(path.read_text())
    for key in ("split_sha256", "split_path"):
        broken = raw.copy()
        broken.pop(key)
        path.write_text(yaml.safe_dump(broken))
        with pytest.raises(ValueError):
            load_research_run(path, tmp_path)
    split_path = tmp_path / "split.json"
    split = json.loads(split_path.read_text())
    split["periods"][1]["first_week"] = 11
    split_path.write_text(json.dumps(split))
    raw["split_sha256"] = sha256_file(split_path)
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(ValueError, match="temporal"):
        load_research_run(path, tmp_path)
    path = _fixture(tmp_path)
    (tmp_path / "dictionary.csv").write_text("altered")
    with pytest.raises(ValueError, match="dictionary SHA"):
        load_research_run(path, tmp_path)


def test_whitelist_and_lineage_fail_closed(tmp_path):
    config = load_research_run(_fixture(tmp_path), tmp_path)
    artifacts = rebuild_metadata(config)
    decisions = yaml.safe_load(config.decisions.read_text())
    dictionary = pd.read_csv(config.dictionary, keep_default_na=False)
    profile = artifacts["registry"][
        [
            "feature_name",
            "missing_count",
            "missing_rate",
            "n_unique_observed",
            "min_observed",
            "max_observed",
            "minus_one_count",
            "minus_999_count",
            "plus_999999_count",
        ]
    ]
    pairs = pd.DataFrame(columns=["feature_a", "feature_b"])
    with pytest.raises(ValueError, match="approved whitelist"):
        build_metadata(dictionary, profile, pairs, decisions, ["p_missing", "p"])
    decisions["derived_features"][0]["source_features"] = "forbidden"
    with pytest.raises(ValueError, match="unapproved source"):
        build_metadata(dictionary, profile, pairs, decisions, ["p", "p_missing"])
    bad = pd.DataFrame(
        {
            "case_id": [1, 2, 3],
            "date_decision": ["2020-01-01"] * 3,
            "MONTH": ["2020-01"] * 3,
            "WEEK_NUM": [10] * 3,
            "target": [0] * 3,
            "p_missing": [0] * 3,
            "p": [1.0] * 3,
        }
    )
    with pytest.raises(ValueError, match="columns"):
        validate_research_mart(
            bad, config, artifacts["registry"], artifacts["derived_spec"], "Train"
        )
