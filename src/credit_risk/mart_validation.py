"""Boundary checks and in-memory Train inputs for research modeling."""

import pandas as pd

SERVICE_FIELDS = ["case_id", "date_decision", "MONTH", "WEEK_NUM", "target"]
TRAIN_METADATA_FIELDS = ["case_id", "date_decision", "MONTH", "WEEK_NUM"]


def prepare_research_inputs(
    mart: pd.DataFrame,
    predictor_names: list[str],
    registry: pd.DataFrame,
    derived_spec: pd.DataFrame,
    *,
    first_week: int,
    last_week: int,
    expected_rows: int,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Split a validated research mart without fitting or altering features."""
    if (
        len(predictor_names) != len(set(predictor_names))
        or set(predictor_names) & set(SERVICE_FIELDS)
        or mart.columns.tolist() != SERVICE_FIELDS + predictor_names
    ):
        raise ValueError(
            "Mart columns must equal service fields plus unique predictors"
        )
    if (
        len(mart) != expected_rows
        or mart.case_id.isna().any()
        or not mart.case_id.is_unique
        or mart[TRAIN_METADATA_FIELDS].isna().any().any()
        or not mart.WEEK_NUM.between(first_week, last_week).all()
        or mart.target.isna().any()
        or not mart.target.isin([0, 1]).all()
    ):
        raise ValueError("Mart violates Train row, key, time or target invariants")
    if (
        not registry.feature_name.is_unique
        or not derived_spec.feature_name.is_unique
        or set(registry.feature_name) & set(derived_spec.feature_name)
    ):
        raise ValueError("Registry or derived specification has ambiguous names")
    raw_status = registry.set_index("feature_name").research_status.to_dict()
    derived_rows = derived_spec.set_index("feature_name")
    for name in predictor_names:
        if name in raw_status:
            if raw_status[name] != "research_eligible":
                raise ValueError(f"Raw predictor is not research eligible: {name}")
        elif name in derived_rows.index:
            record = derived_rows.loc[name]
            sources = record.source_features.split("|")
            if (
                record.implementation_status != "implemented_experimental_train_only"
                or not sources
                or any(
                    raw_status.get(source) != "research_eligible" for source in sources
                )
            ):
                raise ValueError(f"Derived predictor has unapproved sources: {name}")
        else:
            raise ValueError(
                f"Predictor is missing from registry/specification: {name}"
            )
        if not pd.api.types.is_numeric_dtype(mart[name]):
            raise ValueError(f"Predictor is not numeric: {name}")
    x_train = mart[predictor_names].copy()
    y_train = mart["target"].copy()
    train_metadata = mart[TRAIN_METADATA_FIELDS].copy()
    return x_train, y_train, train_metadata


# Keep the Stage 1 API for existing notebooks and tests.
prepare_train_inputs = prepare_research_inputs
