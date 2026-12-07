"""Synthetic, credit-data-free explanation invariants."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from credit_risk.explainability import (
    checked_additivity,
    explain_frozen,
    global_importance,
)


def test_additive_scale_and_failures():
    values = np.array([[0.2, -0.3], [0.4, 0.1]])
    baseline = np.array([-1.0, -1.0])
    margin = baseline + values.sum(axis=1)
    result = checked_additivity(
        values,
        baseline,
        margin,
        expit(margin),
        margin_tolerance=1e-12,
        pd_tolerance=1e-12,
    )
    assert result["margin_max_abs_error"] < 1e-12
    with pytest.raises(ValueError, match="additivity"):
        checked_additivity(
            values,
            baseline,
            margin + 0.1,
            expit(margin),
            margin_tolerance=1e-12,
            pd_tolerance=1e-12,
        )
    with pytest.raises(ValueError, match="scale"):
        checked_additivity(
            values,
            baseline,
            margin,
            expit(margin) + 0.1,
            margin_tolerance=1e-12,
            pd_tolerance=1e-12,
        )
    with pytest.raises(ValueError, match="Invalid"):
        checked_additivity(
            values,
            baseline[:1],
            margin,
            expit(margin),
            margin_tolerance=1e-12,
            pd_tolerance=1e-12,
        )


def test_exact_linear_decomposition_and_order():
    x = pd.DataFrame({"a": [-2.0, -1.0, 1.0, 2.0], "b": [1.0, 2.0, 1.0, 3.0]})
    y = [0, 0, 1, 1]
    model = Pipeline(
        [("schema", FunctionTransformer()), ("classifier", LogisticRegression())]
    ).fit(x, y)
    values, baseline, margin, transformed = explain_frozen("M04", model, x, ["a", "b"])
    assert transformed.columns.tolist() == ["a", "b"]
    checked_additivity(
        values,
        baseline,
        margin,
        model.predict_proba(x)[:, 1],
        margin_tolerance=1e-12,
        pd_tolerance=1e-12,
    )
    with pytest.raises(ValueError, match="order"):
        explain_frozen("M04", model, x, ["b", "a"])


def test_importance_names_and_determinism():
    values = np.array([[1.0, 0.2], [-3.0, 0.5]])
    first = global_importance(values, ["a", "b"])
    assert first.feature.tolist() == ["a", "b"]
    pd.testing.assert_frame_equal(first, global_importance(values, ["a", "b"]))
    with pytest.raises(ValueError, match="names"):
        global_importance(values, ["a", "a"])
