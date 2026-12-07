"""Synthetic checks for Russian metric explanations and dynamic wording."""

import math

import pytest

from credit_risk.metric_guide import GUIDES, format_metric_value, interpret_metric


def test_all_requested_metrics_have_complete_explanations():
    assert len(GUIDES) == 40
    assert len({guide.group for guide in GUIDES.values()}) == 6
    for guide in GUIDES.values():
        assert all(
            getattr(guide, field)
            for field in (
                "full_name",
                "definition",
                "business",
                "usage",
                "formula",
                "value_range",
                "direction",
                "reference",
                "example",
                "limitation",
            )
        )
    assert "fixed slope" in GUIDES["calibration-in-the-large"].full_name
    assert "Свободный" in GUIDES["calibration intercept"].full_name
    assert "универсального" in GUIDES["Gini"].limitation


def test_percent_and_absolute_values_and_undefined():
    assert format_metric_value("PD", 0.025) == "2.50%"
    assert format_metric_value("Approval Rate", 0.8) == "80.00%"
    assert format_metric_value("Gini", 0.4) == "0.4000"
    assert format_metric_value("PDO", 50) == "50.0 балла"
    assert format_metric_value("O/E", math.nan) == "не определено"
    assert "не определена" in interpret_metric("Expected Bad Rate", math.nan)


@pytest.mark.parametrize(
    "name,needle",
    [
        ("ROC-AUC", "Выше"),
        ("Gini", "Выше"),
        ("KS", "Выше"),
        ("AP", "Выше"),
        ("Lift", "Выше 1"),
        ("Brier", "Ниже"),
        ("Log Loss", "Ниже"),
        ("O/E", "Ближе к 1"),
        ("calibration-in-the-large", "Ближе к 0"),
        ("calibration slope", "Ближе к 1"),
        ("PSI", "Ближе к 0"),
        ("CSI", "Ближе к 0"),
        ("VIF", "Ближе к 1"),
        ("EL", "Ниже"),
        ("Expected Profit", "Выше"),
    ],
)
def test_metric_direction(name, needle):
    assert needle in GUIDES[name].direction


def test_gini_auc_and_ap_use_population_context_without_quality_cutoff():
    result = interpret_metric("Gini", 0.4, context="синтетическая модель")
    assert "0.7000" in result and "70.00%" in result and "ties" in result
    assert "производственной пригодности" in result
    ap = interpret_metric("AP", 0.2, bad_rate=0.05)
    assert "5.00%" in ap and "одинаковых наблюдениях" in ap


@pytest.mark.parametrize(
    "value,expected",
    [
        (0.8, "ожидаемых Bad выше наблюдаемой"),
        (1.2, "наблюдаемых Bad выше ожидаемой"),
        (1.0, "совпадают"),
    ],
)
def test_oe_opposite_scenarios(value, expected):
    assert expected in interpret_metric("O/E", value)


@pytest.mark.parametrize(
    "name,value,status,word",
    [
        ("PSI", 0.05, "Green", "небольшой"),
        ("PSI", 0.15, "Amber", "заметный"),
        ("CSI", 0.30, "Red", "сильный"),
    ],
)
def test_drift_statuses_are_diagnostic(name, value, status, word):
    result = interpret_metric(name, value, status=status)
    assert status in result and word in result and "не доказывает" in result


def test_drift_without_saved_status_uses_current_config_instead_of_fixed_cutoff():
    assert "порогами текущей конфигурации" in interpret_metric("PSI", 0.15)


@pytest.mark.parametrize(
    "value,verdict",
    [(0.015, "соблюдает"), (0.025, "нарушает")],
)
def test_expected_bad_rate_uses_selected_appetite(value, verdict):
    result = interpret_metric("Expected Bad Rate", value, appetite=0.02)
    assert verdict in result and "2.00%" in result


def test_unbounded_metrics_have_no_invented_scale():
    for name in (
        "O/E",
        "PSI",
        "CSI",
        "Expected Profit",
        "SHAP",
        "feature contribution",
    ):
        assert any(
            token in GUIDES[name].value_range for token in ("∞", "действительн", "≥0")
        )
