"""Synthetic and optional verified-local Streamlit behavior checks."""

from pathlib import Path
from shutil import copy2

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app/dashboard.py"
SECTIONS = (
    "Обзор проекта",
    "Данные и EDA",
    "Признаки и WoE",
    "Сравнение моделей",
    "Скоринговая карта",
    "Калибровка PD",
    "Валидация моделей",
    "Интерпретация моделей",
    "Мониторинг",
    "Кредитная политика",
    "Словарь терминов",
)


def test_synthetic_demo_all_sections_without_artifacts():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert app.sidebar.radio[0].value == "Синтетическая демонстрация"
    for section in SECTIONS:
        app.sidebar.selectbox[0].set_value(section).run()
        assert not app.exception, section
        assert any("СИНТЕТИЧЕСКАЯ ДЕМОНСТРАЦИЯ" in item.value for item in app.info)
    assert any(metric.label == "ROC-AUC" for metric in app.metric)
    assert any(
        "синтетическая демонстрация" in item.value and "ties" in item.value
        for item in app.info
    )
    app.sidebar.selectbox[0].set_value("Кредитная политика").run()
    assert app.slider


def test_missing_local_artifacts_has_actionable_message(tmp_path):
    copied = tmp_path / "app/dashboard.py"
    copied.parent.mkdir()
    copy2(APP, copied)
    app = AppTest.from_file(str(copied), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Проверенные локальные результаты").run()
    assert not app.exception
    assert any("артефакты отсутствуют" in item.value for item in app.error)
    app.sidebar.radio[0].set_value("Синтетическая демонстрация").run()
    assert not app.exception


@pytest.mark.skipif(
    not (APP.parents[1] / "dist/task025/manifest.json").exists(),
    reason="Private research artifacts are absent in CI",
)
def test_verified_local_all_pages_and_controls():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Проверенные локальные результаты").run()
    for section in SECTIONS:
        app.sidebar.selectbox[0].set_value(section).run()
        assert not app.exception, section
        assert not any("Раздел недоступен" in item.value for item in app.error), section
    app.sidebar.selectbox[0].set_value("Признаки и WoE").run()
    factor = next(s for s in app.selectbox if s.label == "Фактор WoE")
    chosen = factor.options[1].split(" — ")[0]
    factor.set_value(chosen).run()
    assert not app.exception
    assert any(chosen in header.value for header in app.subheader)
    app.sidebar.selectbox[0].set_value("Скоринговая карта").run()
    assert {"Исходный балл", "Исходная PD", "Откалиброванная PD"}.issubset(
        {m.label for m in app.metric}
    )
    app.sidebar.selectbox[0].set_value("Интерпретация моделей").run()
    model = next(s for s in app.selectbox if s.label == "Модель")
    model.set_value("M07").run()
    assert not app.exception
    app.sidebar.selectbox[0].set_value("Валидация моделей").run()
    validation_model = next(
        s for s in app.selectbox if s.label == "Модель для CAP и децилей"
    )
    validation_model.set_value("M07").run()
    explanation = next(
        s for s in app.selectbox if s.label == "Показатель для пояснения"
    )
    explanation.set_value("Gini").run()
    assert any(
        "M07, OOT" in item.value and "Соответствующая ROC-AUC" in item.value
        for item in app.info
    )
    app.sidebar.selectbox[0].set_value("Словарь терминов").run()
    glossary_model = next(s for s in app.selectbox if s.label == "Модель для пояснения")
    glossary_model.set_value("M07").run()
    period = next(r for r in app.radio if r.label == "Период для пояснения")
    period.set_value("OOT").run()
    assert any("M07, OOT" in item.value for item in app.info)
    app.sidebar.selectbox[0].set_value("Кредитная политика").run()
    cutoff = next(n for n in app.number_input if n.label == "Порог откалиброванной PD")
    cutoff.set_value(0.0).run()
    assert not app.exception
    assert any("нарушает лимит" in item.value for item in app.error)
    assert any(
        "Одобрено" in frame.value.columns and frame.value["Одобрено"].iloc[0] == 0
        for frame in app.dataframe
    )
