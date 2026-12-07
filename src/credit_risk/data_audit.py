"""Small reusable integrity checks for a single-table data audit."""

import pandas as pd

REQUIRED_COLUMNS = ("case_id", "date_decision", "MONTH", "WEEK_NUM", "target")


def nonchronological_week_boundaries(dates: pd.Series, weeks: pd.Series) -> int:
    """Count week boundaries without strictly later decision dates."""
    cohorts = (
        pd.DataFrame({"date": dates, "week": weeks})
        .dropna()
        .groupby("week")["date"]
        .agg(first="min", last="max")
        .sort_index()
    )
    if len(cohorts) < 2:
        return 0
    return int((cohorts["first"].iloc[1:] <= cohorts["last"].shift().iloc[1:]).sum())


def core_integrity_issues(frame: pd.DataFrame) -> list[str]:
    """Return key and target problems without stopping an exploratory notebook."""
    issues: list[str] = []
    missing_columns = [name for name in REQUIRED_COLUMNS if name not in frame.columns]
    if missing_columns:
        issues.append("Missing required columns: " + ", ".join(missing_columns))

    if "case_id" in frame.columns:
        missing_keys = int(frame["case_id"].isna().sum())
        duplicate_keys = int(frame["case_id"].dropna().duplicated().sum())
        if missing_keys:
            issues.append(f"Missing case_id values: {missing_keys}")
        if duplicate_keys:
            issues.append(f"Duplicate case_id values: {duplicate_keys}")

    if "target" in frame.columns:
        missing_targets = int(frame["target"].isna().sum())
        invalid_targets = int(
            (~frame["target"].isin([0, 1]) & frame["target"].notna()).sum()
        )
        if missing_targets:
            issues.append(f"Missing target values: {missing_targets}")
        if invalid_targets:
            issues.append(f"Non-binary target values: {invalid_targets}")
    return issues


def temporal_integrity_issues(frame: pd.DataFrame) -> list[str]:
    """Check parseable dates, matching months, and nonnegative integer weeks."""
    issues: list[str] = []
    if "date_decision" not in frame.columns:
        return issues
    dates = pd.to_datetime(frame["date_decision"], format="%Y-%m-%d", errors="coerce")
    invalid_dates = int(dates.isna().sum())
    if invalid_dates:
        issues.append(f"Invalid date_decision values: {invalid_dates}")

    if "MONTH" in frame.columns:
        months = pd.to_datetime(frame["MONTH"], format="%Y-%m", errors="coerce")
        invalid_months = int(months.isna().sum())
        mismatch = int(
            (
                dates.notna()
                & months.notna()
                & (dates.dt.to_period("M") != months.dt.to_period("M"))
            ).sum()
        )
        if invalid_months:
            issues.append(f"Invalid MONTH values: {invalid_months}")
        if mismatch:
            issues.append(f"MONTH/date_decision mismatches: {mismatch}")

    if "WEEK_NUM" in frame.columns:
        weeks = pd.to_numeric(frame["WEEK_NUM"], errors="coerce")
        invalid_weeks = int((weeks.isna() | (weeks < 0) | (weeks % 1 != 0)).sum())
        if invalid_weeks:
            issues.append(f"Invalid WEEK_NUM values: {invalid_weeks}")
        valid = dates.notna() & weeks.notna() & (weeks >= 0) & (weeks % 1 == 0)
        violations = nonchronological_week_boundaries(dates[valid], weeks[valid])
        if violations:
            issues.append(f"Non-chronological WEEK_NUM boundaries: {violations}")
    return issues
