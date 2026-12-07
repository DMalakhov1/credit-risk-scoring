"""Synthetic boundary checks for Train matrix preparation."""

import pandas as pd
import pytest

from credit_risk.mart_validation import prepare_train_inputs


def _sample_inputs():
    mart = pd.DataFrame(
        {
            "case_id": [1, 2],
            "date_decision": ["2020-01-01", "2020-01-02"],
            "MONTH": ["2020-01", "2020-01"],
            "WEEK_NUM": [50, 50],
            "target": [0, 1],
            "raw_allowed": [1.0, None],
            "derived_allowed": [0, 1],
        }
    )
    registry = pd.DataFrame(
        {
            "feature_name": ["raw_allowed", "raw_review"],
            "research_status": ["research_eligible", "review"],
        }
    )
    derived = pd.DataFrame(
        {
            "feature_name": ["derived_allowed"],
            "source_features": ["raw_allowed"],
            "implementation_status": ["implemented_experimental_train_only"],
        }
    )
    return mart, registry, derived


def test_prepare_train_inputs_keeps_target_and_metadata_out_of_x() -> None:
    mart, registry, derived = _sample_inputs()
    x_train, y_train, train_metadata = prepare_train_inputs(
        mart,
        ["raw_allowed", "derived_allowed"],
        registry,
        derived,
        first_week=50,
        last_week=71,
        expected_rows=2,
    )
    assert x_train.shape == (2, 2)
    assert x_train.columns.tolist() == ["raw_allowed", "derived_allowed"]
    assert pd.isna(x_train.raw_allowed.iloc[1])
    assert y_train.tolist() == [0, 1]
    assert train_metadata.columns.tolist() == [
        "case_id",
        "date_decision",
        "MONTH",
        "WEEK_NUM",
    ]
    x_train.iloc[0, 0] = 100
    assert mart.raw_allowed.iloc[0] == 1.0


@pytest.mark.parametrize(
    "forbidden", ["target", "case_id", "date_decision", "WEEK_NUM"]
)
def test_prepare_train_inputs_rejects_service_field_in_x(forbidden: str) -> None:
    mart, registry, derived = _sample_inputs()
    with pytest.raises(ValueError):
        prepare_train_inputs(
            mart,
            ["raw_allowed", forbidden, "derived_allowed"],
            registry,
            derived,
            first_week=50,
            last_week=71,
            expected_rows=2,
        )


def test_prepare_train_inputs_rejects_review_and_bad_keys() -> None:
    mart, registry, derived = _sample_inputs()
    mart["raw_review"] = [2.0, 3.0]
    with pytest.raises(ValueError):
        prepare_train_inputs(
            mart,
            ["raw_allowed", "derived_allowed", "raw_review"],
            registry,
            derived,
            first_week=50,
            last_week=71,
            expected_rows=2,
        )
    mart = mart.drop(columns="raw_review")
    mart.loc[1, "case_id"] = 1
    with pytest.raises(ValueError):
        prepare_train_inputs(
            mart,
            ["raw_allowed", "derived_allowed"],
            registry,
            derived,
            first_week=50,
            last_week=71,
            expected_rows=2,
        )


def test_prepare_train_inputs_rejects_derived_from_review_source() -> None:
    mart, registry, derived = _sample_inputs()
    derived.loc[0, "source_features"] = "raw_review"
    with pytest.raises(ValueError):
        prepare_train_inputs(
            mart,
            ["raw_allowed", "derived_allowed"],
            registry,
            derived,
            first_week=50,
            last_week=71,
            expected_rows=2,
        )
