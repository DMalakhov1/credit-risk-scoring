"""Deterministic expressions for experimental, Train-only feature review."""

import numpy as np
import pandas as pd


def missing_indicator(values: pd.Series) -> pd.Series:
    """Return 1 for NULL and 0 for every observed value, including -1 and zero."""
    return values.isna().astype("int8")


def minus_one_indicator(values: pd.Series) -> pd.Series:
    """Keep NULL distinct while flagging an observed numeric -1."""
    if not pd.api.types.is_numeric_dtype(values):
        raise TypeError("minus_one_indicator requires numeric values")
    result = pd.Series(pd.NA, index=values.index, dtype="Int8")
    observed = values.notna()
    result.loc[observed] = values.loc[observed].eq(-1).astype("int8")
    return result


def log1p_nonnegative(values: pd.Series) -> pd.Series:
    """Experimentally log-transform finite nonnegative values; preserve input."""
    if not pd.api.types.is_numeric_dtype(values):
        raise TypeError("log1p_nonnegative requires numeric values")
    result = pd.Series(np.nan, index=values.index, dtype="float64")
    valid = values.notna() & np.isfinite(values) & values.ge(0)
    result.loc[valid] = np.log1p(values.loc[valid].astype("float64"))
    return result


def denominator_diagnostics(
    numerator: pd.Series, denominator: pd.Series
) -> dict[str, int]:
    """Count ratio edge cases without calculating an unapproved ratio."""
    if not numerator.index.equals(denominator.index):
        raise ValueError("Numerator and denominator indexes must match")
    if not all(pd.api.types.is_numeric_dtype(s) for s in (numerator, denominator)):
        raise TypeError("Ratio diagnostics require numeric values")
    return {
        "both_observed_positive_denominator": int(
            (numerator.notna() & denominator.gt(0)).sum()
        ),
        "numerator_missing": int(numerator.isna().sum()),
        "denominator_missing": int(denominator.isna().sum()),
        "denominator_zero": int(denominator.eq(0).sum()),
        "denominator_negative": int(denominator.lt(0).sum()),
    }
