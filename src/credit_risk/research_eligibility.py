"""Explicit retrospective research decisions; no point-in-time certification."""

import pandas as pd

EXPECTED_EXCLUSIONS = frozenset(
    {
        "days360_512L",
        "sex_738L",
        "familystate_447L",
        "language1_981M",
        "age",
        "maritalst_385M",
    }
)

# Each entry is an individual decision on one formerly review-only field.
# Research eligibility permits a Train-only candidate proposal, not model fitting
# or production use until source timestamps, lineage and target maturity are audited.
REVIEW_DECISIONS: dict[str, tuple[str, str]] = {
    "maxdpdfrom6mto36m_3546853P": (
        "research_eligible",
        (
            "Окно 6–36 месяцев описывает прошлую просрочку; дата отсчёта "
            "и P-кодировка не подтверждены."
        ),
    ),
    "maxdpdlast12m_727P": (
        "research_eligible",
        (
            "Максимум за 12 месяцев экономически осмыслен как история; "
            "cutoff до решения неизвестен."
        ),
    ),
    "maxdpdlast24m_143P": (
        "research_eligible",
        (
            "Длинное окно истории описано источником; пересечение с "
            "12-месячным окном не отбираем по target."
        ),
    ),
    "maxdpdlast3m_392P": (
        "research_eligible",
        (
            "Короткое окно прошлой просрочки; точная дата снимка и "
            "преобразование P неизвестны."
        ),
    ),
    "maxdpdlast6m_474P": (
        "research_eligible",
        "Шестимесячная история может отражать недавнюю дисциплину; cutoff не доказан.",
    ),
    "numinstls_657L": (
        "research_eligible",
        (
            "Счётчик взносов без пропусков на Train; охват договоров и "
            "время агрегирования неизвестны."
        ),
    ),
    "numinstlsallpaid_934L": (
        "review",
        (
            "Счётчик оплаченных взносов превышает numinstls в "
            "176 422 Train строках; база счёта неясна."
        ),
    ),
    "pctinstlsallpaidlat10d_839L": (
        "review",
        (
            "Процент поздних платежей имеет неизвестный знаменатель и "
            "окно; возможны платежи после решения."
        ),
    ),
    "totalsettled_863A": (
        "review",
        (
            "Сумма платежей может включать платежи после решения; "
            "A-преобразование и cutoff неизвестны."
        ),
    ),
    "totaldebt_9A": (
        "review",
        (
            "Почти совпадает с currdebt, но отличается в 795 Train "
            "строках; смысл расхождений неизвестен."
        ),
    ),
    "currdebt_22A": (
        "review",
        (
            "Текущий долг зависит от момента снимка; почти дублирует "
            "totaldebt и имеет неизвестную A-шкалу."
        ),
    ),
    "credamount_770A": (
        "research_eligible",
        (
            "На Train сумма положительна (2 000–600 000); годится для "
            "экспериментального log1p, но заявочная/одобренная версия не "
            "установлена."
        ),
    ),
    "mobilephncnt_593L": (
        "review",
        (
            "Совместное пользование мобильным номером может кодировать "
            "домохозяйство и социальный proxy."
        ),
    ),
    "homephncnt_628L": (
        "review",
        (
            "Количество домашних телефонов может отражать доступ к связи "
            "и социальный proxy."
        ),
    ),
    "numactivecreds_622L": (
        "research_eligible",
        (
            "Число активных кредитов экономически осмысленно как "
            "нагрузка; snapshot неизвестен."
        ),
    ),
    "applicationcnt_361L": (
        "review",
        (
            "Связь заявок по email может включать будущие заявки и proxy "
            "семейной/цифровой доступности."
        ),
    ),
    "applications30d_658L": (
        "review",
        (
            "30-дневное окно заявок названо, но отсечка и включение "
            "текущей заявки неизвестны."
        ),
    ),
    "applicationscnt_1086L": (
        "review",
        "Связь заявок по телефону может включать будущие записи и социальный proxy.",
    ),
    "applicationscnt_464L": (
        "review",
        (
            "Заявки других клиентов того же работодателя создают proxy "
            "работодателя; окно/cutoff не доказаны."
        ),
    ),
    "applicationscnt_629L": (
        "review",
        (
            "Семидневный счётчик по работодателю может включать соседние "
            "будущие заявки и proxy."
        ),
    ),
    "avgdbddpdlast24m_3658932P": (
        "research_eligible",
        (
            "Средняя история DPD/DBD наблюдается с отрицательными "
            "значениями и -1; только исходный уровень."
        ),
    ),
    "amtinstpaidbefduel24m_4187115A": (
        "review",
        (
            "Источники расходятся: сумма против числа взносов; "
            "семантика, A-шкала и время неизвестны."
        ),
    ),
    "maxdbddpdlast1m_3658939P": (
        "research_eligible",
        (
            "Недавний DPD/DBD имеет 61.2% NULL и -1; эти состояния "
            "исследуются раздельно без замены."
        ),
    ),
    "maxdbddpdtollast12m_3658940P": (
        "research_eligible",
        (
            "Исторический максимум с tolerance; смысл tolerance и P/-1 "
            "остаётся неизвестным."
        ),
    ),
    "maxdbddpdtollast6m_4187119P": (
        "research_eligible",
        "Исторический максимум за 6 месяцев; высокий NULL и -1 не перекодируем.",
    ),
    "numinstpaidlate1d_3546852L": (
        "research_eligible",
        (
            "Счётчик поздних взносов (27.1% NULL) возможен как исходный "
            "сигнал; cutoff неизвестен."
        ),
    ),
    "numberofqueries_373L": (
        "research_eligible",
        (
            "Счётчик бюро-запросов; на Train равен days360 с той же "
            "маской NULL, но период не подтверждён."
        ),
    ),
    "days120_123L": (
        "research_eligible",
        (
            "Бюро-показатель окна 120 дней можно исследовать отдельно; "
            "единица и база счёта неизвестны."
        ),
    ),
    "days180_256L": (
        "research_eligible",
        (
            "Бюро-показатель окна 180 дней можно исследовать отдельно; "
            "сопоставимость с 120/360 не доказана."
        ),
    ),
    "days30_165L": (
        "research_eligible",
        (
            "Бюро-показатель 30 дней допускает исследование исходного "
            "уровня; долю к total пока не строим."
        ),
    ),
    "days90_310L": (
        "research_eligible",
        (
            "Бюро-показатель 90 дней допускает исходное исследование; "
            "границы окна неизвестны."
        ),
    ),
    "education_927M": (
        "review",
        (
            "Маскированное образование — вероятный социальный proxy; "
            "категории не расшифрованы."
        ),
    ),
    "incometype_1044T": (
        "review",
        (
            "Категории типа дохода включают HANDICAPPED; возможен proxy "
            "инвалидности/здоровья."
        ),
    ),
    "empl_employedtotal_800L": (
        "review",
        (
            "Стаж имеет 63.0% NULL на Train; процесс сбора и социальный "
            "proxy не объяснены."
        ),
    ),
    "mainoccupationinc_384A": (
        "research_eligible",
        (
            "Доход экономически релевантен как исходный уровень; "
            "период/валюта/A-шкала и один ноль неизвестны."
        ),
    ),
    "requesttype_4525192L": (
        "review",
        (
            "Тип внешнего запроса содержит SOCIAL/PENSION и может "
            "раскрывать социальный статус."
        ),
    ),
    "description_5085714M": (
        "review",
        (
            "Источники расходятся: продукт или категория клиента; "
            "маскированный возможный proxy."
        ),
    ),
}


def assess_research_eligibility(registry: pd.DataFrame) -> pd.DataFrame:
    """Apply individually reviewed research statuses to a complete 006A registry."""
    required = {"feature_name", "assessment_status", "assessment_reason"}
    if not required.issubset(registry.columns) or not registry.feature_name.is_unique:
        raise ValueError("Require a unique 006A feature registry")
    excluded = set(
        registry.loc[registry.assessment_status.eq("exclude"), "feature_name"]
    )
    review = set(registry.loc[registry.assessment_status.eq("review"), "feature_name"])
    if excluded != EXPECTED_EXCLUSIONS or review != set(REVIEW_DECISIONS):
        raise ValueError(
            "006A statuses changed; review mapping needs an explicit update"
        )
    result = registry.copy()
    result["research_status"] = result.feature_name.map(
        {name: decision[0] for name, decision in REVIEW_DECISIONS.items()}
    )
    result["research_eligibility_reason"] = result.feature_name.map(
        {name: decision[1] for name, decision in REVIEW_DECISIONS.items()}
    )
    excluded_mask = result.assessment_status.eq("exclude")
    result.loc[excluded_mask, "research_status"] = "exclude"
    result.loc[excluded_mask, "research_eligibility_reason"] = result.loc[
        excluded_mask, "assessment_reason"
    ]
    result["production_eligibility"] = "blocked_point_in_time_unverified"
    result.loc[excluded_mask, "production_eligibility"] = "excluded"
    result["point_in_time_verified"] = False
    result["research_scope"] = "retrospective_train_only_conditional"
    return result
