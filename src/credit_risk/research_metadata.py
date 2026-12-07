"""Versioned, Train-only research metadata construction without model fitting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd
import yaml

from .compute import sha256_file
from .eda import load_approved_train
from .mart_validation import SERVICE_FIELDS, prepare_research_inputs


@dataclass(frozen=True)
class Period:
    first_week: int
    last_week: int
    rows: int


@dataclass(frozen=True)
class ResearchRunConfig:
    root: Path
    scope: str
    source: Path
    source_sha256: str
    split: Path
    dictionary: Path
    whitelist: Path
    decisions: Path
    sql: Path
    output: Path
    periods: dict[str, Period]


def load_research_run(path: Path, root: Path) -> ResearchRunConfig:
    """Load trusted expectations; never infer expected rows from observed data."""
    root = root.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = {
        "schema_version",
        "scope",
        "source_path",
        "split_path",
        "split_sha256",
        "dictionary_path",
        "dictionary_sha256",
        "whitelist_path",
        "whitelist_sha256",
        "decisions_path",
        "decisions_sha256",
        "sql_path",
        "sql_sha256",
        "output_path",
    }
    if not isinstance(raw, dict) or not required.issubset(raw):
        raise ValueError("Missing research run configuration fields")
    if raw["schema_version"] != "research-run-1" or not raw["scope"]:
        raise ValueError("Unsupported research run configuration")

    def inside(name: str) -> Path:
        value = raw[name]
        if not isinstance(value, str) or not value or Path(value).is_absolute():
            raise ValueError(f"Invalid relative path: {name}")
        result = (root / value).resolve()
        if not result.is_relative_to(root):
            raise ValueError(f"Path escapes project root: {name}")
        return result

    paths = {
        name: inside(f"{name}_path")
        for name in (
            "source",
            "split",
            "dictionary",
            "whitelist",
            "decisions",
            "sql",
            "output",
        )
    }
    for name in ("split", "dictionary", "whitelist", "decisions", "sql"):
        digest = raw[f"{name}_sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or sha256_file(paths[name]) != digest
        ):
            raise ValueError(f"Trusted {name} SHA-256 differs")
    expected_names = ("Train", "Validation", "Calibration", "OOT")
    split = json.loads(paths["split"].read_text(encoding="utf-8"))
    specs = split.get("periods")
    if (
        not isinstance(specs, list)
        or tuple(p.get("split") if isinstance(p, dict) else None for p in specs)
        != expected_names
    ):
        raise ValueError("Missing or unordered temporal periods")
    periods = {}
    previous_end = None
    for name, item in zip(expected_names, specs, strict=True):
        if not isinstance(item, dict) or not {
            "first_week",
            "last_week",
            "applications",
        }.issubset(item):
            raise ValueError(f"Invalid period: {name}")
        first, last, rows = (
            item[key] for key in ("first_week", "last_week", "applications")
        )
        if (
            any(type(x) is not int for x in (first, last, rows))
            or first > last
            or rows < 1
            or (previous_end is not None and first <= previous_end)
        ):
            raise ValueError(f"Invalid temporal expectations: {name}")
        periods[name] = Period(first, last, rows)
        previous_end = last
    source_sha256 = split.get("source_sha256")
    if (
        not isinstance(source_sha256, str)
        or len(source_sha256) != 64
        or sha256_file(paths["source"]) != source_sha256
    ):
        raise ValueError("Trusted source SHA-256 differs")
    return ResearchRunConfig(
        root,
        raw["scope"],
        paths["source"],
        source_sha256,
        paths["split"],
        paths["dictionary"],
        paths["whitelist"],
        paths["decisions"],
        paths["sql"],
        paths["output"],
        periods,
    )


def approved_names(config: ResearchRunConfig) -> list[str]:
    raw = yaml.safe_load(config.whitelist.read_text(encoding="utf-8"))
    names = raw.get("predictors") if isinstance(raw, dict) else None
    if (
        not isinstance(names, list)
        or not names
        or len(names) != len(set(names))
        or set(names) & set(SERVICE_FIELDS)
    ):
        raise ValueError("Invalid approved predictor whitelist")
    return names


def _strong_pairs(
    train: pd.DataFrame, predictors: pd.DataFrame, *, min_periods: int, threshold: float
) -> pd.DataFrame:
    proxy = predictors.notes.str.contains("sensitive|proxy", case=False, regex=True)
    names = [
        name
        for name in predictors.loc[~proxy, "feature_name"]
        if pd.api.types.is_numeric_dtype(train[name])
    ]
    pearson = train[names].corr(method="pearson", min_periods=min_periods)
    spearman = train[names].corr(method="spearman", min_periods=min_periods)
    rows = []
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            r, rho = pearson.loc[left, right], spearman.loc[left, right]
            if pd.notna(r) and pd.notna(rho) and max(abs(r), abs(rho)) >= threshold:
                rows.append({"feature_a": left, "feature_b": right})
    return pd.DataFrame(rows, columns=["feature_a", "feature_b"])


def profile_train(
    train: pd.DataFrame,
    dictionary: pd.DataFrame,
    *,
    min_periods: int,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute deterministic descriptive inputs from approved Train rows only."""
    predictors = dictionary.loc[~dictionary.feature_group.isin(["metadata", "target"])]
    if not dictionary.feature_name.is_unique or not set(
        predictors.feature_name
    ).issubset(train):
        raise ValueError("Dictionary and Train schema differ")
    rows = []
    for name in predictors.feature_name:
        s = train[name]
        observed = s.dropna()
        numeric = pd.api.types.is_numeric_dtype(s)
        rows.append(
            {
                "feature_name": name,
                "missing_count": int(s.isna().sum()),
                "missing_rate": float(s.isna().mean()),
                "n_unique_observed": int(s.nunique(dropna=True)),
                "min_observed": float(observed.min())
                if numeric and len(observed)
                else float("nan"),
                "max_observed": float(observed.max())
                if numeric and len(observed)
                else float("nan"),
                "minus_one_count": int(s.eq(-1).sum()) if numeric else 0,
                "minus_999_count": int(s.eq(-999).sum()) if numeric else 0,
                "plus_999999_count": int(s.eq(999999).sum()) if numeric else 0,
            }
        )
    return pd.DataFrame(rows), _strong_pairs(
        train, predictors, min_periods=min_periods, threshold=threshold
    )


def build_metadata(
    dictionary: pd.DataFrame,
    profile: pd.DataFrame,
    strong_pairs: pd.DataFrame,
    decisions: dict,
    names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build registry, derived spec, candidates and lineage from decisions."""
    if decisions.get("schema_version") != "research-metadata-1":
        raise ValueError("Unsupported metadata decisions")
    predictors = dictionary.loc[~dictionary.feature_group.isin(["metadata", "target"])]
    if (
        not dictionary.feature_name.is_unique
        or not profile.feature_name.is_unique
        or set(profile.feature_name) != set(predictors.feature_name)
        or set(decisions["assessments"]) != set(predictors.feature_name)
    ):
        raise ValueError("Dictionary, profile and decision schema differ")
    registry = predictors.merge(profile, on="feature_name", validate="one_to_one")
    assessments = decisions["assessments"]
    registry["assessment_status"] = [
        assessments[name]["status"] for name in registry.feature_name
    ]
    registry["assessment_reason"] = [
        assessments[name]["reason"] for name in registry.feature_name
    ]
    registry["decision_time_assessment"] = "unverified"
    registry.loc[registry.feature_name.eq("age"), "decision_time_assessment"] = (
        "post_decision_reference"
    )
    registry["sensitive_proxy_assessment"] = "not_flagged_in_dictionary"
    registry.loc[
        registry.notes.str.contains("sensitive|proxy", case=False, regex=True),
        "sensitive_proxy_assessment",
    ] = "review_proxy"
    excluded = set(
        registry.loc[registry.assessment_status.eq("exclude"), "feature_name"]
    )
    registry.loc[
        registry.feature_name.isin(excluded - {"days360_512L"}),
        "sensitive_proxy_assessment",
    ] = "excluded_sensitive_or_social"
    registry.loc[
        registry.feature_name.eq("days360_512L"), "sensitive_proxy_assessment"
    ] = "excluded_redundant"
    registry["strong_pair_count"] = [
        int((strong_pairs.feature_a.eq(name) | strong_pairs.feature_b.eq(name)).sum())
        for name in registry.feature_name
    ]
    registry["assessment_evidence"] = (
        "local Train profile + feature dictionary + source documentation"
    )
    registry["research_status"] = [
        assessments[name]["research_status"] for name in registry.feature_name
    ]
    registry["research_eligibility_reason"] = [
        assessments[name]["research_reason"] for name in registry.feature_name
    ]
    if (
        not set(registry.research_status).issubset(
            {"research_eligible", "review", "exclude"}
        )
        or not registry.loc[registry.assessment_status.eq("exclude"), "research_status"]
        .eq("exclude")
        .all()
    ):
        raise ValueError("Invalid research eligibility decisions")
    registry["production_eligibility"] = "blocked_point_in_time_unverified"
    registry.loc[registry.assessment_status.eq("exclude"), "production_eligibility"] = (
        "excluded"
    )
    registry["point_in_time_verified"] = False
    registry["research_scope"] = "retrospective_train_only_conditional"
    derived = pd.DataFrame(decisions["derived_features"])
    if not derived.feature_name.is_unique or set(derived.feature_name) & set(
        registry.feature_name
    ):
        raise ValueError("Ambiguous derived feature names")
    raw = registry.loc[
        registry.research_status.eq("research_eligible"),
        ["feature_name", "production_eligibility"],
    ].copy()
    raw["feature_kind"] = "raw"
    raw["source_features"] = raw.feature_name
    raw["research_status"] = "research_eligible"
    new = derived.loc[
        derived.implementation_status.eq("implemented_experimental_train_only"),
        ["feature_name", "source_features"],
    ].copy()
    new["feature_kind"] = "derived_experimental"
    new["research_status"] = "research_eligible"
    new["production_eligibility"] = "blocked_point_in_time_unverified"
    if any(
        set(value.split("|")) - set(raw.feature_name) for value in new.source_features
    ):
        raise ValueError("Derived feature uses unapproved source")
    candidates = pd.concat([raw, new], ignore_index=True)
    if candidates.feature_name.tolist() != names:
        raise ValueError("Candidate order differs from approved whitelist")
    by_name = registry.set_index("feature_name")
    by_derived = derived.set_index("feature_name")
    lineage_rows = []
    for name in names:
        if name in by_name.index:
            item = by_name.loc[name]
            lineage_rows.append(
                {
                    "feature_name": name,
                    "feature_kind": "raw",
                    "source_features": name,
                    "source_table": item.source_table,
                    "availability_at_decision": item.availability_at_decision,
                    "research_status": item.research_status,
                    "production_eligibility": item.production_eligibility,
                    "formula": "source value unchanged",
                    "methodological_note": item.research_eligibility_reason,
                }
            )
        else:
            item = by_derived.loc[name]
            sources = item.source_features.split("|")
            lineage_rows.append(
                {
                    "feature_name": name,
                    "feature_kind": "derived_experimental",
                    "source_features": item.source_features,
                    "source_table": "|".join(
                        sorted({by_name.loc[source].source_table for source in sources})
                    ),
                    "availability_at_decision": "unknown",
                    "research_status": "research_eligible",
                    "production_eligibility": "blocked_point_in_time_unverified",
                    "formula": item.mathematical_formula,
                    "methodological_note": item.leakage_risk,
                }
            )
    return registry, derived, candidates, pd.DataFrame(lineage_rows)


def rebuild_metadata(config: ResearchRunConfig) -> dict[str, pd.DataFrame]:
    """Rebuild only in memory; caller chooses a new destination after checks."""
    split = json.loads(config.split.read_text(encoding="utf-8"))
    dictionary = pd.read_csv(config.dictionary, keep_default_na=False)
    decisions = yaml.safe_load(config.decisions.read_text(encoding="utf-8"))
    with duckdb.connect() as connection:
        train = load_approved_train(
            connection, config.source, split, config.source_sha256
        )
    rules = decisions["profile_rules"]
    if (
        type(rules.get("correlation_min_periods")) is not int
        or rules["correlation_min_periods"] < 2
        or not 0 < float(rules.get("strong_pair_threshold", 0)) <= 1
    ):
        raise ValueError("Invalid Train profile rules")
    profile, pairs = profile_train(
        train,
        dictionary,
        min_periods=rules["correlation_min_periods"],
        threshold=float(rules["strong_pair_threshold"]),
    )
    registry, derived, candidates, lineage = build_metadata(
        dictionary, profile, pairs, decisions, approved_names(config)
    )
    period = config.periods["Train"]
    if (
        len(train) != period.rows
        or not train.WEEK_NUM.between(period.first_week, period.last_week).all()
    ):
        raise ValueError("Train differs from trusted expectations")
    with duckdb.connect() as connection:
        mart = connection.execute(
            config.sql.read_text(encoding="utf-8"),
            [str(config.source), period.first_week, period.last_week],
        ).df()
    validate_research_mart(mart, config, registry, derived, "Train")
    return {
        "registry": registry,
        "derived_spec": derived,
        "candidates": candidates,
        "lineage": lineage,
    }


def validate_research_mart(
    mart: pd.DataFrame,
    config: ResearchRunConfig,
    registry: pd.DataFrame,
    derived: pd.DataFrame,
    period: str,
) -> None:
    """Validate research input against trusted period and approved lineage."""
    expected = config.periods[period]
    prepare_research_inputs(
        mart,
        approved_names(config),
        registry,
        derived,
        first_week=expected.first_week,
        last_week=expected.last_week,
        expected_rows=expected.rows,
    )
