"""Hand-computed WoE/IV, zero counts, and special/missing labels."""

import math

import numpy as np
import pytest

from credit_risk.woe import numeric_bin_labels, woe_iv_table


def test_woe_direction_and_iv_without_smoothing() -> None:
    rows, iv = woe_iv_table(
        ["low", "low", "low", "high", "high", "high"],
        [0, 0, 1, 0, 1, 1],
        alpha=0,
        bin_order=["low", "high"],
    )
    assert rows[0]["good"] == 2 and rows[0]["bad"] == 1
    assert rows[0]["good_distribution"] == pytest.approx(2 / 3)
    assert rows[0]["bad_distribution"] == pytest.approx(1 / 3)
    assert rows[0]["woe"] == pytest.approx(math.log(2))
    assert rows[1]["woe"] == pytest.approx(-math.log(2))
    assert iv == pytest.approx(2 * math.log(2) / 3)


def test_zero_class_smoothing_and_degenerate_inputs() -> None:
    rows, iv = woe_iv_table(
        ["a", "a", "b", "b"],
        [0, 0, 1, 1],
        alpha=0.5,
        bin_order=["a", "b", "missing"],
    )
    assert rows[0]["woe"] == pytest.approx(math.log(5))
    assert rows[1]["woe"] == pytest.approx(-math.log(5))
    assert rows[2]["count"] == 0 and rows[2]["woe"] == 0
    assert all(row["zero_class_smoothed"] for row in rows[:2])
    assert iv == pytest.approx(4 * math.log(5) / 3)
    with pytest.raises(ValueError, match="Zero-class"):
        woe_iv_table(["a", "a", "b", "b"], [0, 0, 1, 1], alpha=0)
    with pytest.raises(ValueError, match="both target classes"):
        woe_iv_table(["a", "b"], [1, 1])


def test_numeric_bins_separate_missing_special_and_out_of_range() -> None:
    labels = numeric_bin_labels(
        [None, -1, -100, 0, 5, 10, 100], [0, 10], special_values=[-1]
    )
    assert labels.tolist() == [
        "missing",
        "special_-1",
        "bin_0",
        "bin_1",
        "bin_1",
        "bin_2",
        "bin_2",
    ]
    with pytest.raises(ValueError):
        numeric_bin_labels([1, np.inf], [0])
    with pytest.raises(ValueError):
        numeric_bin_labels([1, 2], [1, 1])
