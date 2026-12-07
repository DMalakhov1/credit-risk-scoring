"""Pure presentation rules and integrity gates for the local research UI."""

# ruff: noqa: E501  # Educational labels are kept as readable sentences.

from __future__ import annotations

import json
from pathlib import Path

import yaml

from .compute import sha256_file

TERMS = {
    "PD": (
        "Вероятность дефолтного события",
        "Ожидаемая доля Bad; не индивидуальная гарантия исхода.",
    ),
    "LGD": (
        "Доля потерь при событии",
        "Сценарный параметр; фактическая LGD здесь не измерена.",
    ),
    "EAD": (
        "Экспозиция на момент события",
        "В сценариях принята равной 1 условной единице.",
    ),
    "EL": ("Ожидаемые потери", "EL = PD × LGD × EAD; здесь только сценарная величина."),
    "Bad Rate": (
        "Наблюдаемая доля Bad",
        "Bad / число размеченных заявок; нужна созревшая целевая переменная.",
    ),
    "Approval Rate": (
        "Доля одобрений",
        "Доля заявок с PD ≤ cut-off; равные PD не разделяются.",
    ),
    "WoE": (
        "Вес доказательства",
        "ln(доля Good / доля Bad) в бине; рассчитан на Train.",
    ),
    "IV": (
        "Информационная ценность",
        "Сумма по бинам (GoodShare − BadShare) × WoE; одномерная диагностика.",
    ),
    "VIF": (
        "Инфляция дисперсии",
        "1/(1−R²): показывает линейную избыточность признака среди других.",
    ),
    "Logistic Regression": (
        "Логистическая регрессия",
        "Линейная сумма признаков на шкале log-odds преобразуется в PD.",
    ),
    "PDO": (
        "Баллы за удвоение шансов Good:Bad",
        "При PDO=50 удвоение этих шансов добавляет 50 баллов.",
    ),
    "odds": (
        "Шансы",
        "Отношение вероятностей Good к Bad либо Bad к Good; направление указывайте явно.",
    ),
    "score": (
        "Сырой скоринговый балл",
        "Непрерывная шкала M04, вычисляется из raw PD; calibrated PD не меняет балл.",
    ),
    "ROC-AUC": (
        "Площадь под ROC",
        "Вероятность, что случайный Bad ранжирован рискованнее Good.",
    ),
    "Gini": (
        "Качество ранжирования",
        "2 × ROC-AUC − 1; не является accuracy или мерой калибровки.",
    ),
    "KS": (
        "Разделение классов",
        "Максимальное расстояние между кумулятивными долями Bad и Good.",
    ),
    "AP": (
        "Средняя точность",
        "Площадь под ступенчатой precision–recall кривой; зависит от доли Bad.",
    ),
    "Lift": (
        "Концентрация Bad",
        "Доля Bad в верхнем риск-дециле относительно всей популяции.",
    ),
    "CAP": (
        "Кривая накопления Bad",
        "Показывает, какую долю Bad захватывает верхняя доля заявок по риску.",
    ),
    "Brier": (
        "Средняя квадратичная ошибка PD",
        "Среднее (PD − target)²; меньше лучше.",
    ),
    "Log Loss": (
        "Логарифмическая потеря",
        "Штрафует уверенные ошибочные PD; меньше лучше.",
    ),
    "O/E": (
        "Наблюдаемое / ожидаемое",
        "Сумма Bad / сумма PD; ниже 1 означает среднее завышение PD.",
    ),
    "PSI": (
        "Сдвиг распределения PD",
        "Сравнение долей в фиксированных Train-бинах; 0.10/0.25 — эвристические пороги.",
    ),
    "CSI": (
        "Сдвиг распределения фактора",
        "PSI для фактора; missing/special рассматриваются отдельно.",
    ),
    "SHAP": (
        "Аддитивное объяснение деревьев",
        "Вклад в raw log-odds; не причинный эффект и не процентные пункты PD.",
    ),
    "cut-off": (
        "Порог одобрения",
        "Одобрение при calibrated PD ≤ cut-off; замороженный порог не меняется.",
    ),
    "Risk Appetite": (
        "Допустимый риск",
        "Ограничение на ожидаемую Bad Rate среди одобренных.",
    ),
    "Train": (
        "Обучение, недели 50–71",
        "Только здесь fit преобразований и базовых моделей.",
    ),
    "Validation": (
        "Валидация, недели 72–80",
        "Диагностика raw моделей и early stopping бустингов.",
    ),
    "Calibration": (
        "Калибровка, недели 81–85",
        "Fit 81–83; выбор метода и политика 84–85.",
    ),
    "OOT": (
        "Отложенный период, недели 86–91",
        "Однократная оценка замороженных моделей и политик.",
    ),
    "Data Leakage": (
        "Утечка информации",
        "Признак или процедура использует недоступные на дату решения сведения.",
    ),
    "Target Maturity": (
        "Созревание целевой переменной",
        "Неизвестный срок наблюдения исхода ограничивает интерпретацию.",
    ),
}

FEATURE_RU = {
    "maxdpdfrom6mto36m_3546853P": "Максимальное DPD за окно 6–36 месяцев до контрольной даты",
    "maxdpdlast12m_727P": "Максимальное DPD за 12 месяцев",
    "maxdpdlast24m_143P": "Максимальное DPD за 24 месяца",
    "maxdpdlast3m_392P": "Максимальное DPD за 3 месяца",
    "maxdpdlast6m_474P": "Максимальное DPD за 6 месяцев",
    "numinstls_657L": "Число взносов",
    "credamount_770A": "Сумма кредита или лимит карты; исходные единицы не подтверждены",
    "numactivecreds_622L": "Число активных кредитов",
    "avgdbddpdlast24m_3658932P": "Среднее число дней относительно срока платежа за 24 месяца",
    "maxdbddpdlast1m_3658939P": "Максимальное число дней относительно срока платежа за месяц",
    "maxdbddpdtollast12m_3658940P": "Максимальное число дней с допуском за 12 месяцев",
    "maxdbddpdtollast6m_4187119P": "Максимальное число дней с допуском за 6 месяцев",
    "numinstpaidlate1d_3546852L": "Число взносов с опозданием более одного дня",
    "numberofqueries_373L": "Число запросов в кредитное бюро",
    "days120_123L": "Запросы бюро за 120 дней",
    "days180_256L": "Запросы бюро за 180 дней",
    "days30_165L": "Запросы бюро за 30 дней",
    "days90_310L": "Запросы бюро за 90 дней",
    "mainoccupationinc_384A": "Доход от основной занятости; исходные единицы не подтверждены",
}


def risk_message(met: bool) -> str:
    return (
        "Лимит ожидаемой Bad Rate соблюдён."
        if met
        else "Лимит ожидаемой Bad Rate нарушен."
    )


def oe_message(value: float) -> str:
    return (
        "Средняя PD ниже наблюдаемой доли Bad."
        if value > 1
        else "Средняя PD выше наблюдаемой доли Bad."
        if value < 1
        else "Средняя PD совпадает с наблюдаемой долей Bad."
    )


def ci_message(low: float, high: float) -> str:
    return (
        "Интервал включает ноль: различие не установлено этим bootstrap."
        if low <= 0 <= high
        else "Интервал не включает ноль; вывод условен на фиксированных моделях."
    )


def drift_message(status: str) -> str:
    return {
        "Green": "Зелёный: ниже 0.10",
        "Amber": "Жёлтый: от 0.10 до 0.25",
        "Red": "Красный: от 0.25",
    }[status]


def verified_diagnostics(root: Path, freeze: dict) -> dict:
    """Reject absent/changed optional diagnostics; never silently show stale plots."""
    anchors = yaml.safe_load((root / "configs/dashboard_aux_v1.yaml").read_text())
    if set(anchors) != {
        "dist/task024/scorecard_integrity.json",
        "dist/task024/calibration_diagnostics.json",
        "dist/task024/synthetic_profiles.json",
        "dist/task025/manifest.json",
    }:
        raise ValueError("Неполный список контрольных SHA диагностик")
    for name, digest in anchors.items():
        if sha256_file(root / name) != digest:
            raise ValueError(f"Изменён диагностический артефакт: {name}")
    d24 = root / "dist/task024"
    d25 = root / "dist/task025"
    integrity = json.loads((d24 / "scorecard_integrity.json").read_text())
    calibration = json.loads((d24 / "calibration_diagnostics.json").read_text())
    synthetic = json.loads((d24 / "synthetic_profiles.json").read_text())
    shap = json.loads((d25 / "manifest.json").read_text())
    if any(
        item["freeze_id"] != freeze["freeze_id"]
        for item in (integrity, calibration, shap)
    ):
        raise ValueError("Диагностика относится к другому freeze ID")
    for metadata in (integrity, calibration):
        for name, digest in metadata["source_artifact_sha256"].items():
            if sha256_file(root / name) != digest:
                raise ValueError(f"Изменён вход диагностики: {name}")
    if set(shap["models"]) != {"M04", "M05", "M07"}:
        raise ValueError("Неполный комплект объяснений")
    for period, digest in shap["data_hashes"].items():
        if (
            period not in ("train", "validation")
            or sha256_file(root / f"data/processed/feature_mart_{period}.parquet")
            != digest
        ):
            raise ValueError(f"Изменена витрина объяснений: {period}")
    for path, digest in (
        ("configs/task025_explainability.yaml", shap["config_sha256"]),
        ("scripts/run_task025_explainability.py", shap["script_sha256"]),
        ("src/credit_risk/explainability.py", shap["explainability_source_sha256"]),
    ):
        if sha256_file(root / path) != digest:
            raise ValueError(f"Изменён код или config объяснений: {path}")
    for model, record in shap["models"].items():
        frozen = freeze["models_and_calibrators"][model]
        if (
            record["model_sha256"] != frozen["base_sha256"]
            or record["bundle_sha256"] != frozen["bundle_sha256"]
        ):
            raise ValueError(f"Изменена связь объяснения с моделью: {model}")
        directory = d25 / model
        for name, digest in record["output_sha256"].items():
            if sha256_file(directory / name) != digest:
                raise ValueError(f"Изменён артефакт объяснений: {model}/{name}")
    return {
        "integrity": integrity,
        "calibration": calibration,
        "synthetic": synthetic,
        "shap": shap,
    }
