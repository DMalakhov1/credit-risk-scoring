"""Boundary cases for experimental Train-only feature expressions."""

import numpy as np
import pandas as pd
import pytest

from credit_risk.features import (
    denominator_diagnostics,
    log1p_nonnegative,
    minus_one_indicator,
    missing_indicator,
)


def test_missing_indicator_keeps_zero_and_minus_one_observed() -> None:
    source = pd.Series([None, 0.0, -1.0, np.nan, 3.0])
    original = source.copy()
    assert missing_indicator(source).tolist() == [1, 0, 0, 1, 0]
    pd.testing.assert_series_equal(source, original)


def test_minus_one_indicator_distinguishes_null_from_observed_values() -> None:
    source = pd.Series([None, -1.0, -2.0, 0.0, 4.0])
    result = minus_one_indicator(source)
    assert str(result.dtype) == "Int8"
    assert pd.isna(result.iloc[0])
    assert result.iloc[1:].tolist() == [1, 0, 0, 0]
    assert source.iloc[1] == -1.0
    with pytest.raises(TypeError):
        minus_one_indicator(pd.Series(["-1", None]))


def test_log1p_nonnegative_handles_null_zero_negative_and_preserves_input() -> None:
    source = pd.Series([None, 0.0, -1.0, 1.0, 99.0, np.inf])
    original = source.copy()
    result = log1p_nonnegative(source)
    assert pd.isna(result.iloc[0])
    assert result.iloc[1] == 0.0
    assert pd.isna(result.iloc[2])
    assert result.iloc[3] == pytest.approx(np.log(2.0))
    assert result.iloc[4] == pytest.approx(np.log(100.0))
    assert pd.isna(result.iloc[5])
    pd.testing.assert_series_equal(source, original)


def test_denominator_diagnostics_counts_null_zero_negative_without_dividing() -> None:
    numerator = pd.Series([1.0, 2.0, 3.0, None, 5.0])
    denominator = pd.Series([2.0, 0.0, -1.0, 4.0, None])
    assert denominator_diagnostics(numerator, denominator) == {
        "both_observed_positive_denominator": 1,
        "numerator_missing": 1,
        "denominator_missing": 1,
        "denominator_zero": 1,
        "denominator_negative": 1,
    }
    with pytest.raises(ValueError):
        denominator_diagnostics(numerator, denominator.rename(index={0: 10}))
