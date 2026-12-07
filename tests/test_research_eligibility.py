"""Synthetic checks for the two-level feature eligibility decision."""

from pathlib import Path

import pandas as pd
import pytest

from credit_risk.research_eligibility import (
    EXPECTED_EXCLUSIONS,
    REVIEW_DECISIONS,
    assess_research_eligibility,
)


def _baseline_registry() -> pd.DataFrame:
    path = Path(__file__).resolve().parents[1] / "configs/feature_dictionary.csv"
    dictionary = pd.read_csv(path)
    registry = dictionary.loc[
        ~dictionary.feature_group.isin(["metadata", "target"]), ["feature_name"]
    ].copy()
    registry["assessment_status"] = registry.feature_name.map(
        lambda name: "exclude" if name in EXPECTED_EXCLUSIONS else "review"
    )
    registry["assessment_reason"] = "006A decision"
    return registry


def test_each_review_field_has_individual_research_decision() -> None:
    registry = _baseline_registry()
    assert len(registry) == 43
    assert set(REVIEW_DECISIONS) == set(registry.feature_name) - EXPECTED_EXCLUSIONS
    assert len({reason for _, reason in REVIEW_DECISIONS.values()}) == 37
    result = assess_research_eligibility(registry)
    assert result.research_status.value_counts().to_dict() == {
        "research_eligible": 19,
        "review": 18,
        "exclude": 6,
    }
    assert result.point_in_time_verified.eq(False).all()  # noqa: E712
    assert (
        set(result.loc[result.production_eligibility.eq("excluded"), "feature_name"])
        == EXPECTED_EXCLUSIONS
    )
    assert (
        result.loc[
            result.research_status.eq("research_eligible"), "production_eligibility"
        ]
        .eq("blocked_point_in_time_unverified")
        .all()
    )
    assert (
        result.loc[
            result.feature_name.isin(
                ["incometype_1044T", "description_5085714M", "numinstlsallpaid_934L"]
            ),
            "research_status",
        ]
        .eq("review")
        .all()
    )


def test_changed_exclusion_or_unreviewed_field_requires_explicit_update() -> None:
    registry = _baseline_registry()
    registry.loc[registry.feature_name.eq("age"), "assessment_status"] = "review"
    with pytest.raises(ValueError):
        assess_research_eligibility(registry)
    registry = _baseline_registry()
    registry.loc[registry.feature_name.eq("numinstls_657L"), "assessment_status"] = (
        "exclude"
    )
    with pytest.raises(ValueError):
        assess_research_eligibility(registry)
