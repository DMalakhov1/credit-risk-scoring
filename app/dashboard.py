"""Русскоязычный локальный аналитический интерфейс замороженного исследования."""

# ruff: noqa: E501  # Local UI copy is kept as readable single strings.

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.special import logit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credit_risk.calibration import clipped  # noqa: E402
from credit_risk.dashboard_ui import (  # noqa: E402
    FEATURE_RU,
    TERMS,
    ci_message,
    oe_message,
    risk_message,
    verified_diagnostics,
)
from credit_risk.development_freeze import CALIBRATION_RUNS  # noqa: E402
from credit_risk.metric_guide import (  # noqa: E402
    GUIDES,
    format_metric_value,
    interpret_metric,
)
from credit_risk.oot_validation import apply_frozen_policy  # noqa: E402
from credit_risk.report import (  # noqa: E402
    load_report_data,
    load_verified_report_manifest,
)
from credit_risk.scorecard import probability_from_score  # noqa: E402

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


def _intro(question: str, meaning: str, limit: str) -> None:
    st.markdown(f"**Исследовательский вопрос:** {question}")
    st.caption(f"Зачем это бизнесу: {meaning}")
    with st.expander("Метод и ограничения"):
        st.write(limit)


def _term(
    name: str,
    value: float | None = None,
    *,
    context: str = "выбранный период",
    status: str | None = None,
    appetite: float | None = None,
    bad_rate: float | None = None,
) -> None:
    if name not in GUIDES:
        definition, interpretation = TERMS[name]
        with st.expander(f"Что означает {name}?"):
            st.write(definition)
            st.write(interpretation)
        return
    guide = GUIDES[name]
    with st.expander(f"{name} — {guide.full_name}"):
        st.markdown(f"**Что это?** {guide.definition}")
        st.markdown(f"**Бизнес-смысл.** {guide.business}")
        st.markdown(f"**Зачем нужна?** {guide.usage}")
        st.markdown("**Как рассчитывается?**")
        st.latex(guide.formula)
        st.markdown(
            f"**Диапазон:** {guide.value_range}. **Предпочтительное направление:** {guide.direction}"
        )
        st.markdown(f"**Случайный или идеальный ориентир:** {guide.reference}")
        st.markdown(f"**Учебный пример:** {guide.example}")
        if value is not None:
            st.info(
                interpret_metric(
                    name,
                    value,
                    context=context,
                    status=status,
                    appetite=appetite,
                    bad_rate=bad_rate,
                )
            )
            if name in {"ROC-AUC", "Gini"} and np.isfinite(value):
                position = value if name == "ROC-AUC" else (value + 1) / 2
                st.progress(float(np.clip(position, 0, 1)))
                st.caption(
                    "Положение в математическом диапазоне, не порог пригодности модели."
                )
        else:
            st.caption(
                "Значение выбранной модели появится там, где сохранена эта метрика."
            )
        st.markdown(f"**Ограничения:** {guide.limitation}")


def _table(frame: pd.DataFrame, title: str, context: str, conclusion: str) -> None:
    frame = frame.rename(
        columns={
            "feature": "Фактор",
            "model": "Модель",
            "week": "Неделя",
            "period": "Период",
            "status": "Статус",
            "csi": "CSI",
            "psi": "PSI",
            "missing_rate": "Доля пропусков",
            "mean_pd": "Средняя PD",
            "observed_br": "Наблюдаемая BR",
            "observed_over_expected": "O/E",
            "bad_count": "Число Bad",
            "count": "Число заявок",
            "bin_low_risk_first": "Дециль от низкого риска",
            "lift": "Lift",
            "good": "Число Good",
            "bad": "Число Bad",
            "good_distribution": "Доля Good от всех Good",
            "bad_distribution": "Доля Bad от всех Bad",
            "iv_contribution": "Вклад IV",
            "lower_bound": "Нижняя граница",
            "upper_bound": "Верхняя граница",
            "zero_class_smoothed": "Сглажен нулевой класс",
            "woe": "WoE",
            "points": "Баллы",
            "counts": "Численности бинов",
        }
    )
    st.subheader(title)
    st.caption(context)
    st.dataframe(frame, hide_index=True, width="stretch")
    st.caption(conclusion)


def _feature_label(data: dict, name: str) -> str:
    source = name.removeprefix("woe__")
    if source in FEATURE_RU:
        return f"{source} — {FEATURE_RU[source]}"
    dictionary = data["dictionary"].set_index("feature_name")
    derived = data["derived_spec"].set_index("feature_name")
    if source in dictionary.index:
        value = dictionary.loc[source, "economic_meaning"]
    elif source in derived.index:
        value = derived.loc[source, "economic_rationale"]
    else:
        value = "Семантика исходного поля не подтверждена"
    return (
        f"{source} — {value}"
        if pd.notna(value)
        else f"{source} — описание не подтверждено"
    )


@st.cache_data(show_spinner=False)
def _sample_quantiles(
    path: str,
    names: tuple[str, ...],
    count: int,
    seed: int,
    expected_positions_sha: str,
) -> pd.DataFrame:
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    positions = np.sort(
        np.random.default_rng(seed).choice(
            parquet.metadata.num_rows, count, replace=False
        )
    )
    if hashlib.sha256(positions.tobytes()).hexdigest() != expected_positions_sha:
        raise ValueError("Выборка объяснений отличается от сохранённой")
    sampled = parquet.read(columns=list(names)).take(positions).to_pandas()
    return sampled.rank(pct=True)


@st.cache_data(show_spinner=False)
def _weekly_summary(root: str, source_hashes: tuple[str, ...]) -> pd.DataFrame:
    # Hashes are part of the cache key; the historical verifier runs before this call.
    frames = []
    for period in ("train", "validation", "calibration", "oot"):
        path = Path(root) / f"data/processed/feature_mart_{period}.parquet"
        frame = pd.read_parquet(path, columns=["WEEK_NUM", "target"])
        weekly = frame.groupby("WEEK_NUM").target.agg(["size", "mean"]).reset_index()
        weekly["Период"] = period
        frames.append(weekly)
    return pd.concat(frames, ignore_index=True)


def _demo(section: str) -> None:
    """Independent synthetic-only UI path; it never loads project artifacts."""
    rng = np.random.default_rng(42)
    synthetic_pd = np.clip(rng.beta(2, 35, 1000), 1e-6, 1 - 1e-6)
    synthetic_target = rng.binomial(1, synthetic_pd)
    st.info(
        "СИНТЕТИЧЕСКАЯ ДЕМОНСТРАЦИЯ: все показатели и профили созданы в памяти; кредитные данные и модели не загружаются."
    )
    questions = {
        "Обзор проекта": "Как ранжирование, вероятность и политика отвечают на разные вопросы?",
        "Данные и EDA": "Как меняются объём и Bad Rate в синтетической популяции?",
        "Признаки и WoE": "Как условный фактор связан с частотой Bad в бинах?",
        "Сравнение моделей": "Почему модели сравнивают на одних наблюдениях?",
        "Скоринговая карта": "Как балл связан с исходной PD?",
        "Калибровка PD": "Совпадает ли средняя PD с наблюдаемой долей Bad?",
        "Валидация моделей": "Что означает качество ранжирования и его неопределённость?",
        "Интерпретация моделей": "В какой шкале складываются вклады факторов?",
        "Мониторинг": "Как заметить сдвиг распределения до появления target?",
        "Кредитная политика": "Как порог меняет долю одобрений и риск?",
        "Словарь терминов": "Как читать показатели исследования?",
    }
    _intro(
        questions[section],
        "Знакомство с методами без закрытых результатов.",
        "Все числа ниже иллюстративные и не относятся к исследованию v1.0.",
    )
    if section == "Словарь терминов":
        from sklearn.metrics import (
            average_precision_score,
            brier_score_loss,
            log_loss,
            roc_auc_score,
            roc_curve,
        )

        auc = float(roc_auc_score(synthetic_target, synthetic_pd))
        fpr, tpr, _ = roc_curve(synthetic_target, synthetic_pd)
        top_decile = synthetic_pd >= np.quantile(synthetic_pd, 0.9)
        top_fifth = synthetic_pd >= np.quantile(synthetic_pd, 0.8)
        bad_rate = float(synthetic_target.mean())
        _glossary(
            synthetic_values={
                "ROC-AUC": auc,
                "Gini": 2 * auc - 1,
                "KS": float(np.max(tpr - fpr)),
                "Precision": float(synthetic_target[top_decile].mean()),
                "Recall": float(
                    synthetic_target[top_decile].sum() / synthetic_target.sum()
                ),
                "AP": float(average_precision_score(synthetic_target, synthetic_pd)),
                "Lift": float(synthetic_target[top_decile].mean() / bad_rate),
                "CAP": float(
                    synthetic_target[top_fifth].sum() / synthetic_target.sum()
                ),
                "Brier": float(brier_score_loss(synthetic_target, synthetic_pd)),
                "Log Loss": float(log_loss(synthetic_target, synthetic_pd)),
                "O/E": float(synthetic_target.sum() / synthetic_pd.sum()),
                "PD": float(synthetic_pd.mean()),
            },
            synthetic_bad_rate=bad_rate,
        )
        return
    if section == "Кредитная политика":
        cutoff = st.slider("Порог PD для одобрения", 0.0, 0.3, 0.05, 0.005)
        lgd = st.slider("LGD: доля потерь", 0.0, 1.0, 0.5, 0.05)
        margin = st.slider("Маржа", 0.0, 0.5, 0.1, 0.01)
        costs = st.slider("Расходы на EAD", 0.0, 0.1, 0.01, 0.005)
        result = apply_frozen_policy(
            synthetic_target,
            synthetic_pd,
            cutoff=cutoff,
            lgd=lgd,
            margin=margin,
            costs=costs,
            appetite=0.02,
        )
        _table(
            pd.DataFrame([result]).rename(
                columns={
                    "approval_rate": "Доля одобрений",
                    "expected_bad_rate_approved": "Ожидаемая Bad Rate",
                    "observed_bad_rate_approved": "Наблюдаемая Bad Rate",
                    "expected_loss": "Ожидаемые потери",
                    "expected_profit": "Ожидаемая прибыль",
                }
            ),
            "Иллюстративный сценарий",
            "Только синтетическая популяция; EAD=1.",
            risk_message(result["risk_appetite_met"]),
        )
        _term(
            "Approval Rate", result["approval_rate"], context="синтетический сценарий"
        )
        _term(
            "Expected Bad Rate",
            result["expected_approved_br"],
            context="синтетический сценарий",
            appetite=0.02,
        )
        return
    if section == "Скоринговая карта":
        points = st.slider("Иллюстративный балл", 400, 800, 600, 10)
        synthetic_raw_pd = 1 / (1 + np.exp((points - 600) / 72.1 - np.log(0.05)))
        st.metric("Иллюстративная исходная PD", f"{synthetic_raw_pd:.2%}")
        _term("PD", synthetic_raw_pd, context="синтетический профиль")
        st.caption(
            "Учебная формула; это не обученная скоркарта M04 и не откалиброванная PD."
        )
        return
    if section == "Данные и EDA":
        frame = pd.DataFrame(
            {"Неделя": np.repeat(np.arange(1, 11), 100), "Bad": synthetic_target}
        )
        st.line_chart(
            frame.groupby("Неделя").Bad.mean().rename("Синтетическая Bad Rate")
        )
    elif section == "Признаки и WoE":
        bins = pd.DataFrame(
            {
                "Бин": ["Низкое", "Среднее", "Высокое"],
                "Синтетическая Bad Rate": [0.01, 0.03, 0.07],
            }
        )
        st.bar_chart(bins.set_index("Бин"))
        _term("WoE")
    elif section == "Калибровка PD":
        st.line_chart(
            pd.DataFrame(
                {
                    "Средняя синтетическая PD": [0.01, 0.03, 0.06, 0.1],
                    "Иллюстративная BR": [0.015, 0.025, 0.055, 0.11],
                }
            )
        )
        brier = float(np.mean((synthetic_pd - synthetic_target) ** 2))
        st.metric("Синтетический Brier Score", f"{brier:.4f}")
        _term("Brier", brier, context="синтетическая популяция")
    elif section == "Мониторинг":
        st.line_chart(
            pd.DataFrame(
                {
                    "Неделя": range(1, 7),
                    "Иллюстративный PSI": [0.02, 0.04, 0.08, 0.11, 0.09, 0.13],
                }
            ).set_index("Неделя")
        )
        _term("PSI", 0.13, context="синтетическая неделя 6", status="Amber")
    elif section == "Интерпретация моделей":
        st.bar_chart(
            pd.DataFrame(
                {"Фактор": ["A", "B", "C"], "Вклад в raw log-odds": [0.3, -0.2, 0.1]}
            ).set_index("Фактор")
        )
        _term("SHAP")
        _term("feature contribution", 0.3, context="синтетический фактор A")
    else:
        st.line_chart(pd.DataFrame({"Синтетическая PD": np.sort(synthetic_pd)[:100]}))
    st.caption(
        f"{section}: иллюстрация распределения риска, не результат исследования."
    )


def _overview(data: dict, manifest: dict | None) -> None:
    oot = data["oot"]
    _intro(
        "Можно ли использовать исследовательские PD для кредитного решения?",
        "Модели помогают ранжировать риск, оценивать вероятность Bad и сравнивать сценарные правила.",
        "Ретроспективное исследование одной обработанной таблицы; горизонт target, созревание и доступность факторов на дату решения не подтверждены.",
    )
    best = max(v["calibrated_metrics"]["gini"] for v in data["models"].values())
    columns = st.columns(4)
    columns[0].metric("Заявки OOT", f"{oot['rows']:,}")
    columns[1].metric("Исходные факторы", len(data["freeze"]["input_schema"]))
    columns[2].metric("Наблюдаемая Bad Rate OOT", f"{oot['bad'] / oot['rows']:.2%}")
    columns[3].metric("Макс. Gini OOT", f"{best:.3f}", help=GUIDES["Gini"].definition)
    st.caption(
        "Наибольший Gini не означает автоматического назначения Champion: учитываются калибровка, стабильность, экономика и интерпретируемость."
    )
    table = pd.DataFrame(
        [
            {
                "Модель": m,
                "Gini OOT": v["calibrated_metrics"]["gini"],
                "Brier OOT": v["calibrated_metrics"]["brier"],
                "O/E OOT": v["calibrated_metrics"]["observed_over_expected"],
            }
            for m, v in data["models"].items()
        ]
    )
    _table(
        table,
        "Финалисты на замороженном OOT",
        "Недели 86–91, откалиброванная PD, одна популяция.",
        f"Диапазон Gini: {table['Gini OOT'].min():.3f}–{table['Gini OOT'].max():.3f}. Champion не назначен.",
    )
    failed = [
        m
        for m, r in data["policies"]["base_policies"].items()
        if not r["risk_appetite_met"]
    ]
    if failed:
        st.error(
            f"Нарушение ожидаемой Bad Rate среди одобренных по замороженной политике: {', '.join(failed)}."
        )
    st.write(
        "**Ход исследования:** Train 50–71 → Validation 72–80 → Calibration 81–85 → заморозка → OOT 86–91. M00–M07 — сравнение подходов, M04/M05/M07 — финалисты."
    )
    st.info(
        "Статус: RESEARCH ONLY. Права на публикацию производных результатов и production readiness не подтверждены."
    )
    _term("Gini", best, context="максимум среди финалистов, OOT")


def _features(data: dict, manifest: dict | None) -> None:
    _intro(
        "Какие факторы вошли в скоркарту и как они связаны с Bad?",
        "WoE позволяет представить интервалы факторов в логистической модели.",
        "IV одномерен, VIF отражает линейную избыточность; коэффициенты и WoE не доказывают причинность. Точная семантика ряда источников неизвестна.",
    )
    names = data["freeze"]["input_schema"]
    registry = data["registry"].set_index("feature_name")
    rows = [
        {
            "Фактор": name,
            "Описание": _feature_label(data, name).partition(" — ")[2],
            "Исследовательский статус": registry.loc[name, "research_status"]
            if name in registry.index
            else "производный, research_eligible",
        }
        for name in names
    ]
    _table(
        pd.DataFrame(rows),
        "Словарь входных факторов",
        "23 фактора research_eligible; review/exclude в модели не входят.",
        "Технические имена сохранены для связи с lineage; описание не подтверждает доступность на дату решения.",
    )
    feature = st.selectbox(
        "Фактор WoE", names, format_func=lambda n: _feature_label(data, n)
    )
    bins = data["scorecard"]["bin_points"].get(feature)
    if bins:
        diagnostic = data["standard"]["M04"]["binning_diagnostics"][feature]["rows"]
        table = pd.DataFrame(diagnostic).merge(
            pd.DataFrame(bins)[["bin", "points"]], on="bin", how="left"
        )
        table["bin"] = table.apply(lambda row: _bin_label(row.to_dict()), axis=1)
        plot_table = table.rename(
            columns={
                "bin": "Интервал / категория",
                "count": "Число заявок",
                "bad_rate": "Доля Bad",
                "woe": "WoE",
                "iv": "IV",
                "points": "Баллы",
            }
        )
        _table(
            plot_table,
            f"Бины: {feature}",
            "Train 50–71; выбор фактора синхронно меняет таблицу и график.",
            f"Коэффициент M04: {data['standard']['M04']['coefficients']['by_feature'].get('woe__' + feature, float('nan')):.4f}; баллы зависят от WoE и коэффициента.",
        )
        if "WoE" in plot_table:
            st.bar_chart(plot_table.set_index("Интервал / категория")[["WoE"]])
    else:
        reason = data["selection"]["excluded"].get("woe__" + feature, {})
        st.info(
            f"Фактор исключён из M04: точный дубликат Train WoE; сохранён {reason.get('retained', 'другой фактор')}."
        )
    selection = data["selection"]["after"]
    _table(
        pd.DataFrame(
            {
                "Фактор": list(selection["iv_smoothed"]),
                "IV": list(selection["iv_smoothed"].values()),
                "VIF": [selection["vif"].get(n) for n in selection["iv_smoothed"]],
            }
        ),
        "IV и VIF после отбора",
        "Train WoE; двумерные корреляции и знаки коэффициентов доступны в сохранённой диагностике.",
        "Низкий IV или высокий VIF — диагностическая эвристика, а не автоматическое основание исключения.",
    )
    _term("WoE")
    selected_name = "woe__" + feature
    _term(
        "IV", selection["iv_smoothed"].get(selected_name), context=f"{feature}, Train"
    )
    _term("VIF", selection["vif"].get(selected_name), context=f"{feature}, Train")
    _term(
        "Logistic Regression coefficient",
        data["standard"]["M04"]["coefficients"]["by_feature"].get(selected_name),
        context=f"M04, {feature}",
    )


def _models(data: dict, manifest: dict | None) -> None:
    _intro(
        "Какой подход лучше ранжирует риск и сколько ресурсов требует?",
        "Сравнение одинаковой Validation для всех STANDARD-моделей и OOT для трёх финалистов.",
        "FAST не смешивается со STANDARD; калибровка и устойчивость рассматриваются отдельно. M06/M08 отложены.",
    )
    descriptions = {
        "M00": "Dummy: случайная опора",
        "M01": "Logistic Regression P1",
        "M02": "Logistic Regression P2",
        "M03": "WoE + Logistic Regression",
        "M04": "WoE + Train selection + Logistic Regression",
        "M05": "CatBoost, числовые признаки",
        "M07": "XGBoost, числовые признаки",
    }
    validation = [
        {
            "Модель": model,
            "Назначение": descriptions[model],
            "Gini": row["validation"]["gini"],
            "KS": row["validation"]["ks"],
            "AP": row["validation"]["average_precision"],
            "Lift 10%": row["validation"]["lift_top_decile"],
            "Brier": row["validation"]["brier"],
            "Log Loss": row["validation"]["log_loss"],
            "O/E": row["validation"]["observed_over_expected"],
            "Факторов": row["output_feature_count"],
            "Fit, с": row["fit_seconds"],
            "Predict, с": row["predict_seconds"],
            "Peak RSS, GiB": row["peak_rss_bytes_sampled"] / 1024**3,
            "Размер, MiB": row["model_bytes"] / 1024**2,
        }
        for model, row in data["standard"].items()
    ]
    _table(
        pd.DataFrame(validation),
        "STANDARD: исходная PD на Validation",
        "Одни и те же недели 72–80; 23 входных фактора, кроме внутреннего отбора M04.",
        "Сопоставляйте Gini/KS/AP с Brier/Log Loss/O/E и затратами; одна метрика не определяет победителя.",
    )
    st.bar_chart(pd.DataFrame(validation).set_index("Модель")[["Gini"]])
    selected = st.selectbox(
        "Параметры STANDARD-модели", tuple(data["standard"]), key="model_parameters"
    )
    params = data["standard"][selected]["estimator_params"]
    _table(
        pd.DataFrame(
            [{"Параметр": key, "Значение": str(value)} for key, value in params.items()]
        ),
        f"Параметры {selected}",
        "Сохранённая конфигурация эксперимента; имена параметров соответствуют коду.",
        "Параметры здесь не подбираются. Модели градиентного бустинга работают с числовыми признаками без обязательной стандартизации и One-Hot Encoding. В текущем исследовании все входные признаки числовые.",
    )
    values = data["standard"][selected]["validation"]
    context = f"{selected}, Validation 72–80, исходная PD"
    _term("Gini", values["gini"], context=context)
    _term("Brier", values["brier"], context=context)
    _term("Log Loss", values["log_loss"], context=context)


def _calibration(data: dict, manifest: dict | None) -> None:
    _intro(
        "Соответствует ли прогнозируемая PD наблюдаемой частоте Bad?",
        "Ранжирование и точность вероятностей отвечают на разные вопросы.",
        "Калибраторы fit только на неделях 81–83; выбор метода на 84–85 — development, не независимая оценка. OOT не использовался для выбора.",
    )
    rows = [
        {
            "Модель": model,
            "Метод": method,
            "Log Loss, 84–85": values["log_loss"],
            "Brier, 84–85": values["brier"],
            "Выбран": method == result["chosen_method"],
        }
        for model, result in data["calibration"].items()
        for method, values in result["comparison"].items()
    ]
    _table(
        pd.DataFrame(rows),
        "Выбор калибратора",
        "Calibration fit 81–83; selection 84–85. Raw, Platt и Isotonic сравниваются по Log Loss с правилом практической эквивалентности.",
        "Выбранный метод сохранён без fit на неделях 84–85.",
    )
    oot = [
        {
            "Модель": model,
            "Исходный Log Loss": result["raw_metrics"]["log_loss"],
            "Откалиброванный Log Loss": result["calibrated_metrics"]["log_loss"],
            "Наблюдаемая BR": result["calibrated_metrics"]["bad_rate"],
            "Средняя PD": result["calibrated_metrics"]["mean_pd"],
            "O/E": result["calibrated_metrics"]["observed_over_expected"],
        }
        for model, result in data["models"].items()
    ]
    _table(
        pd.DataFrame(oot),
        "Калибровка на OOT",
        "Недели 86–91; исходная и откалиброванная PD замороженных моделей.",
        "; ".join(f"{row['Модель']}: {oe_message(row['O/E'])}" for row in oot)
        + " Причина смещения не установлена.",
    )
    diagnostics = data["extra"]["calibration"]
    model = st.selectbox(
        "Модель для диагностики калибровки", tuple(data["models"]), key="cal_model"
    )
    lines = [row for row in diagnostics["rows"] if row["model"] == model]
    _table(
        pd.DataFrame(
            [
                {
                    "Период": "Разработка 84–85"
                    if row["period"] == "selection"
                    else "OOT 86–91",
                    "PD": "Исходная" if row["pd_kind"] == "raw" else "Откалиброванная",
                    "Фиксированный slope=1: α": row["fixed_slope_alpha"],
                    "Свободный α": row["free_intercept"],
                    "Свободный slope β": row["free_slope"],
                    "Наблюдаемая BR": row["observed_br"],
                    "Средняя PD": row["mean_pd"],
                    "O/E": row["observed_over_expected"],
                }
                for row in lines
            ]
        ),
        "Calibration-in-the-large",
        f"{model}; сохранённая диагностика, clipping {diagnostics['clip_epsilon']:.0e}.",
        "α при фиксированном slope=1 и свободный α отвечают на разные вопросы и могут иметь разные знаки; оценённые коэффициенты не применяются к модели.",
    )
    period = st.radio(
        "Период reliability",
        ("selection", "oot"),
        format_func=lambda x: (
            "Выбор калибратора 84–85" if x == "selection" else "OOT 86–91"
        ),
        horizontal=True,
    )
    kind = st.radio(
        "Вид PD",
        ("raw", "calibrated"),
        format_func=lambda x: "Исходная PD" if x == "raw" else "Откалиброванная PD",
        horizontal=True,
    )
    reliability = next(
        (
            r["bins"]
            for r in diagnostics["reliability"]
            if r["model"] == model and r["period"] == period and r["pd_kind"] == kind
        ),
        None,
    )
    if reliability:
        curves = pd.DataFrame(reliability)
        st.line_chart(
            curves[["mean_pd", "observed_br"]].rename(
                columns={"mean_pd": "Средняя PD", "observed_br": "Наблюдаемая BR"}
            )
        )
        st.caption(
            f"Кривая надёжности: {model}, {period}, {kind}; число заявок по бинам: {', '.join(str(v) for v in curves['count'])}. Совпадение линий означает согласование средних вероятностей и наблюдений в бинах."
        )
    selected_diagnostic = next(
        (row for row in lines if row["period"] == period and row["pd_kind"] == kind),
        None,
    )
    context = f"{model}, {'84–85' if period == 'selection' else 'OOT 86–91'}, {'исходная' if kind == 'raw' else 'откалиброванная'} PD"
    if selected_diagnostic is not None:
        _term("O/E", selected_diagnostic["observed_over_expected"], context=context)
        _term(
            "calibration-in-the-large",
            selected_diagnostic["fixed_slope_alpha"],
            context=context,
        )
        _term(
            "calibration intercept",
            selected_diagnostic["free_intercept"],
            context=context,
        )
        _term("calibration slope", selected_diagnostic["free_slope"], context=context)
    _term(
        "Brier",
        data["models"][model]["calibrated_metrics"]["brier"],
        context=f"{model}, OOT 86–91, откалиброванная PD",
    )


def _scorecard(data: dict, manifest: dict | None) -> None:
    scorecard = data["scorecard"]
    _intro(
        "Как 21 WoE-фактор превращается в сырой балл и PD?",
        "Аддитивная карта показывает вклад каждого интервала в исходный риск.",
        "Профиль ниже синтетический; calibrated PD получена отдельным сохранённым Platt-преобразованием. Непрерывные баллы не округляются.",
    )
    st.write(
        f"M04: Base Score {scorecard['base_score']}, Good:Bad odds {scorecard['base_good_bad_odds']}:1, PDO {scorecard['pdo']}, факторов {len(scorecard['selected_feature_names'])}."
    )
    st.latex(r"Factor=PDO/\ln 2,\quad Offset=BaseScore-Factor\ln(BaseOdds)")
    st.latex(
        r"Score=BasePoints+\sum_j(-Factor\,\beta_j WoE_j),\quad PD_{raw}=\sigma((Offset-Score)/Factor)"
    )
    selected_factor = st.selectbox(
        "Изменить синтетический бин фактора",
        list(scorecard["bin_points"]),
        format_func=lambda n: _feature_label(data, n),
    )
    choices = scorecard["bin_points"][selected_factor]
    selected_bin = st.selectbox(
        "Бин выбранного фактора", choices, format_func=lambda row: _bin_label(row)
    )
    rows = [
        {
            "Фактор": feature,
            "Описание": _feature_label(data, feature).partition(" — ")[2],
            "Бин / значение": _bin_label(
                chosen := selected_bin
                if feature == selected_factor
                else max(bins, key=lambda row: row["count_train"])
            ),
            "WoE": chosen["woe"],
            "Коэффициент": data["standard"]["M04"]["coefficients"]["by_feature"][
                "woe__" + feature
            ],
            "Баллы": chosen["points"],
        }
        for feature, bins in scorecard["bin_points"].items()
    ]
    raw_score = scorecard["base_points"] + sum(row["Баллы"] for row in rows)
    raw_pd = float(
        probability_from_score(
            [raw_score], factor=scorecard["factor"], offset=scorecard["offset"]
        )[0]
    )
    calibrator_path = (
        ROOT
        / "data/processed/calibration_standard"
        / CALIBRATION_RUNS["M04"]
        / "M04.platt.joblib"
    )
    from credit_risk.compute import sha256_file

    if (
        sha256_file(calibrator_path)
        != data["freeze"]["models_and_calibrators"]["M04"]["calibrator_sha256"]
    ):
        raise ValueError("Изменён сохранённый калибратор M04")
    platt = joblib.load(calibrator_path)
    calibrated_pd = float(
        platt.predict_proba(logit(clipped([raw_pd], 1e-6)).reshape(-1, 1))[0, 1]
    )
    st.info(
        "Синтетический профиль: все остальные факторы используют самый частый Train-бин. Реальная заявка не отображается."
    )
    _table(
        pd.DataFrame(rows),
        "Индивидуальные вклады",
        "Синтетический набор бинов; WoE и баллы взяты из замороженной карты M04.",
        "Положительный вклад увеличивает score и снижает raw PD; отрицательный — наоборот.",
    )
    columns = st.columns(3)
    columns[0].metric("Исходный балл", f"{raw_score:.1f}")
    columns[1].metric("Исходная PD", f"{raw_pd:.2%}")
    columns[2].metric("Откалиброванная PD", f"{calibrated_pd:.2%}")
    grid = np.linspace(400, 800, 81)
    st.line_chart(
        pd.DataFrame(
            {
                "Балл": grid,
                "Исходная PD": probability_from_score(
                    grid, factor=scorecard["factor"], offset=scorecard["offset"]
                ),
            }
        ).set_index("Балл")
    )
    st.caption(
        "Теоретическая связь исходного балла M04 и raw PD: при росте балла риск Bad снижается. Calibrated PD не определяет эту шкалу."
    )
    st.bar_chart(pd.DataFrame(rows).set_index("Фактор")[["Баллы"]])
    integrity = data["extra"]["integrity"]["periods"]
    _table(
        pd.DataFrame(
            [
                {
                    "Период": r["period"],
                    "Проверено": r["checked_rows"],
                    "Пропущено": r["skipped_rows"],
                    "Макс. ошибка score": r["errors"]["score_additivity"]["max"],
                }
                for r in integrity
            ]
        ),
        "Полная численная проверка",
        "Validation 72–80 и OOT 86–91; сохранённая диагностика.",
        "Все доступные строки проверены; это численная проверка, не новая оценка качества модели.",
    )
    _term("PDO", float(scorecard["pdo"]), context="непрерывная шкала M04")
    _term("Good:Bad odds", (1 - raw_pd) / raw_pd, context="синтетический профиль M04")
    _term("PD", raw_pd, context="синтетический профиль M04, исходная PD")
    coefficient = data["standard"]["M04"]["coefficients"]["by_feature"][
        "woe__" + selected_factor
    ]
    _term(
        "WoE",
        selected_bin["woe"],
        context=f"{selected_factor}, выбранный синтетический бин",
    )
    _term(
        "feature contribution",
        coefficient * selected_bin["woe"],
        context=f"M04, {selected_factor}, raw log-odds",
    )


def _bin_label(row: dict) -> str:
    name = row["bin"]
    if name == "missing":
        return "Пропуск"
    if "special" in name:
        return (
            "Специальное значение −1"
            if "-1" in name or "minus_one" in name
            else "Специальное значение"
        )
    lower, upper = row.get("lower_bound"), row.get("upper_bound")
    return f"({lower if lower is not None else '−∞'}, {upper if upper is not None else '+∞'}]"


def _data_eda(data: dict, manifest: dict | None) -> None:
    _intro(
        "Как устроена исследовательская популяция и меняется ли она со временем?",
        "Временное разделение позволяет увидеть сдвиг до сравнения моделей.",
        "Точная исходная семантика 18 факторов и зрелость target неизвестны; тренд не доказывает причину сдвига.",
    )
    counts = data["calibration"]["M04"]["counts"]
    populations = pd.DataFrame(
        [
            {
                "Период": "Train",
                "Недели": "50–71",
                "Заявки": data["standard"]["M04"]["train_rows"],
            },
            {
                "Период": "Validation",
                "Недели": "72–80",
                "Заявки": data["standard"]["M04"]["validation"]["rows"],
            },
            {
                "Период": "Calibration fit",
                "Недели": "81–83",
                "Заявки": counts["fit"]["rows"],
            },
            {
                "Период": "Calibration selection",
                "Недели": "84–85",
                "Заявки": counts["selection"]["rows"],
            },
            {"Период": "OOT", "Недели": "86–91", "Заявки": data["oot"]["rows"]},
        ]
    )
    _table(
        populations,
        "Хронологическое разделение",
        "Одна заявка — одна строка; target = наблюдаемый Bad.",
        "Train используется для fit, OOT открыт только после заморозки моделей и политик.",
    )
    hashes = data["freeze"]["input_sha256"]
    weekly = _weekly_summary(
        str(ROOT),
        tuple(hashes[k] for k in ("train_mart", "validation_mart", "calibration_mart"))
        + (data["oot"]["oot_mart_sha256"],),
    )
    st.line_chart(
        weekly.set_index("WEEK_NUM")[["size"]].rename(columns={"size": "Число заявок"})
    )
    st.line_chart(
        weekly.set_index("WEEK_NUM")[["mean"]].rename(
            columns={"mean": "Наблюдаемая Bad Rate"}
        )
    )
    st.caption(
        "Недельные объёмы и Bad Rate на хронологической оси 50–91. Линии показывают наблюдаемый сдвиг, но не его причину. Для расчёта прочитаны только WEEK_NUM и target из уже проверенных витрин."
    )
    st.write(
        "Train: пропуски и специальные значения рассматриваются в биннинге отдельно; сильные корреляции и недельный диапазон среднего WoE сохранены в диагностике отбора."
    )
    factor = st.selectbox(
        "Фактор для распределения Train",
        data["freeze"]["input_schema"],
        format_func=lambda n: _feature_label(data, n),
        key="eda_factor",
    )
    bins = pd.DataFrame(data["standard"]["M04"]["binning_diagnostics"][factor]["rows"])
    bins["Интервал / категория"] = bins.apply(
        lambda row: _bin_label(row.to_dict()), axis=1
    )
    _table(
        bins[
            [
                "Интервал / категория",
                "count",
                "bad_rate",
                "good_distribution",
                "bad_distribution",
            ]
        ],
        "Распределение фактора и target",
        f"{factor}, Train 50–71; отдельные строки для пропусков и специальных значений.",
        "По бинам видна форма распределения и связь с Bad внутри Train; это не доказывает причинность.",
    )
    st.bar_chart(
        bins.set_index("Интервал / категория")[["count"]].rename(
            columns={"count": "Число заявок"}
        )
    )
    pairs = data["selection"]["before"]["pearson_pairs_abs_ge_0_7"]
    if pairs:
        _table(
            pd.DataFrame(pairs),
            "Сильные корреляции WoE",
            "Train 50–71; порог |r| ≥ 0.7.",
            "Корреляция описывает совместное изменение, а не причинную связь.",
        )
    _term("Train")
    _term("OOT")


def _validation(data: dict, manifest: dict | None) -> None:
    _intro(
        "Подтверждается ли качество ранжирования на замороженном OOT?",
        "Сравнение финалистов на одинаковых наблюдениях оценивает дискриминацию и неопределённость.",
        "Парный row bootstrap (1000, seed 42) условен на фиксированных моделях и не учитывает полностью временную зависимость и model selection.",
    )
    rows = [
        {
            "Модель": m,
            "Gini": v["calibrated_metrics"]["gini"],
            "ROC-AUC": v["calibrated_metrics"]["roc_auc"],
            "KS": v["calibrated_metrics"]["ks"],
            "AP": v["calibrated_metrics"]["average_precision"],
            "Lift 10%": v["calibrated_metrics"]["lift_top_decile"],
            "Brier": v["calibrated_metrics"]["brier"],
            "O/E": v["calibrated_metrics"]["observed_over_expected"],
        }
        for m, v in data["models"].items()
    ]
    _table(
        pd.DataFrame(rows),
        "Финалисты на OOT",
        "Недели 86–91; calibrated PD. Gini = 2×ROC-AUC−1, KS — максимальный разрыв кумулятивных классов.",
        "Сравнивайте ранжирование, калибровку и риск вместе; Champion не назначен.",
    )
    st.bar_chart(pd.DataFrame(rows).set_index("Модель")[["Gini"]])
    pairs = [
        {
            "Пара": name,
            "Разница Gini": v["difference"],
            "Нижняя 95%": v["ci_low"],
            "Верхняя 95%": v["ci_high"],
            "Вывод": ci_message(v["ci_low"], v["ci_high"]),
        }
        for name, v in data["bootstrap"]["pairs"].items()
    ]
    _table(
        pd.DataFrame(pairs),
        "Парные доверительные интервалы",
        "Одинаковые OOT-заявки; 1000 повторов, seed 42.",
        "Интервал с нулём не доказывает ни превосходство, ни эквивалентность.",
    )
    model = st.selectbox(
        "Модель для CAP и децилей", tuple(data["models"]), key="validation_model"
    )
    cap = data["models"][model]["cap_deciles"]["cap"]
    st.line_chart(
        pd.DataFrame(
            {
                "Доля заявок": cap["population_share"],
                "Накопленная доля Bad": cap["bad_capture"],
            }
        ).set_index("Доля заявок")
    )
    st.caption(
        f"CAP {model}, OOT 86–91: как быстро верхние по риску заявки захватывают Bad; идеальный порядок поднимался бы быстрее."
    )
    prediction_path = (
        ROOT
        / "data/processed/oot_validation"
        / data["oot"]["run_hash"]
        / f"{model}.predictions.parquet"
    )
    from sklearn.metrics import precision_recall_curve, roc_curve

    from credit_risk.compute import sha256_file

    if sha256_file(prediction_path) != data["models"][model]["prediction_sha256"]:
        raise ValueError("Изменены OOT-прогнозы для ROC/PR")
    predictions = pd.read_parquet(prediction_path, columns=["target", "calibrated_pd"])
    fpr, tpr, _ = roc_curve(predictions.target, predictions.calibrated_pd)
    precision, recall, _ = precision_recall_curve(
        predictions.target, predictions.calibrated_pd
    )
    st.line_chart(
        pd.DataFrame(
            {"Доля Good с ложным сигналом": fpr, "Доля Bad с верным сигналом": tpr}
        ).set_index("Доля Good с ложным сигналом")
    )
    st.line_chart(
        pd.DataFrame({"Полнота": recall, "Точность": precision}).set_index("Полнота")
    )
    st.caption(
        f"ROC и Precision–Recall: {model}, OOT 86–91, calibrated PD; ROC-AUC отражает ранжирование, PR особенно зависит от доли Bad."
    )
    deciles = pd.DataFrame(data["models"][model]["cap_deciles"]["deciles"])
    _table(
        deciles.rename(
            columns={
                "count": "Заявки",
                "bad_count": "Bad",
                "mean_pd": "Средняя PD",
                "observed_br": "Наблюдаемая BR",
                "lift": "Lift",
            }
        ),
        "Децили риска",
        f"{model}, OOT 86–91; бины ранжированы по риску.",
        "Lift показывает концентрацию Bad, а не точность индивидуального решения.",
    )
    weekly = pd.DataFrame(
        [
            {"Неделя": row["week"], "Модель": m, "Gini": row["gini"]}
            for m, result in data["models"].items()
            for row in result["weekly"]
        ]
    )
    st.line_chart(weekly.pivot(index="Неделя", columns="Модель", values="Gini"))
    st.caption(
        "Недельный Gini на OOT 86–91; колебания при шести неделях не эквивалентны rolling validation."
    )
    metric = st.selectbox(
        "Показатель для пояснения",
        (
            "ROC-AUC",
            "Gini",
            "KS",
            "Precision",
            "Recall",
            "AP",
            "Lift",
            "CAP",
            "Brier",
            "O/E",
        ),
        key="validation_explanation_metric",
    )
    metrics = data["models"][model]["calibrated_metrics"]
    metric_keys = {
        "ROC-AUC": "roc_auc",
        "Gini": "gini",
        "KS": "ks",
        "AP": "average_precision",
        "Lift": "lift_top_decile",
        "Brier": "brier",
        "O/E": "observed_over_expected",
    }
    if metric in {"Precision", "Recall"}:
        at_half_recall = int(np.argmin(np.abs(recall - 0.5)))
        value = float(
            precision[at_half_recall]
            if metric == "Precision"
            else recall[at_half_recall]
        )
        context = f"{model}, OOT, точка PR-кривой около Recall 50%"
    elif metric == "CAP":
        at_fifth = int(np.argmin(np.abs(np.asarray(cap["population_share"]) - 0.2)))
        value = float(cap["bad_capture"][at_fifth])
        context = (
            f"{model}, OOT, верхние {cap['population_share'][at_fifth]:.1%} заявок"
        )
    else:
        value = metrics[metric_keys[metric]]
        context = f"{model}, OOT 86–91, откалиброванная PD"
    st.metric(
        metric, format_metric_value(metric, value), help=GUIDES[metric].definition
    )
    _term(metric, value, context=context, bad_rate=metrics.get("bad_rate"))


def _interpretation(data: dict, manifest: dict | None) -> None:
    _intro(
        "Какие факторы формируют прогноз сохранённых моделей?",
        "Вклады помогают объяснить raw model output и проверить его аддитивность.",
        "256 выбранных Train/Validation строк на модель; важность выборочная, не причинная и не доказательство стабильности. Реальные индивидуальные значения не отображаются.",
    )
    shap = data["extra"]["shap"]["models"]
    model = st.selectbox("Модель", tuple(shap), key="shap_model")
    period = st.radio(
        "Период",
        ("train", "validation"),
        format_func=lambda x: "Train 50–71" if x == "train" else "Validation 72–80",
        horizontal=True,
    )
    record = shap[model]
    importance = pd.read_csv(ROOT / "dist/task025" / model / "global_importance.csv")
    _table(
        importance.assign(
            Описание=importance.feature.map(
                lambda n: _feature_label(data, n).partition(" — ")[2]
            )
        ).rename(
            columns={
                "feature": "Фактор",
                "mean_absolute_log_odds_contribution": "Средний |вклад|, log-odds",
            }
        ),
        f"Глобальная важность {model}",
        "Среднее абсолютное значение вклада по ограниченной выборке Train+Validation.",
        "Большая абсолютная величина означает больший вклад в исходный выход модели на этой выборке; направление видно ниже.",
    )
    st.bar_chart(
        importance.head(12).set_index("feature")[
            ["mean_absolute_log_odds_contribution"]
        ]
    )
    feature = st.selectbox(
        "Фактор для распределения вкладов",
        record["feature_names"],
        format_func=lambda n: _feature_label(data, n),
    )
    values = np.load(
        ROOT / "dist/task025" / model / "additive_values.npz", allow_pickle=False
    )["contributions"]
    start = 0 if period == "train" else record["sample_counts"]["train"]
    end = start + record["sample_counts"][period]
    column = record["feature_names"].index(feature)
    top = importance.feature.head(8).tolist()
    sources = tuple(dict.fromkeys(n.removeprefix("woe__") for n in [*top, feature]))
    quantiles = _sample_quantiles(
        str(ROOT / f"data/processed/feature_mart_{period}.parquet"),
        sources,
        record["sample_counts"][period],
        42 if period == "train" else 43,
        data["extra"]["shap"]["sample_positions_sha256"][period],
    )
    import altair as alt

    beeswarm = pd.concat(
        [
            pd.DataFrame(
                {
                    "Фактор": name,
                    "Вклад": values[start:end, record["feature_names"].index(name)],
                    "Квантиль": quantiles[name.removeprefix("woe__")],
                    "Смещение": np.random.default_rng(42 + i).uniform(
                        -0.2, 0.2, end - start
                    ),
                }
            )
            for i, name in enumerate(top)
        ],
        ignore_index=True,
    )
    st.altair_chart(
        alt.Chart(beeswarm)
        .mark_circle(size=30, opacity=0.55)
        .encode(
            x=alt.X("Вклад:Q", title="Вклад в raw log-odds"),
            y=alt.Y("Фактор:N", sort=top, title="Фактор"),
            yOffset="Смещение:Q",
            color=alt.Color(
                "Квантиль:Q",
                scale=alt.Scale(scheme="redblue"),
                title="Квантиль значения",
            ),
        ),
        width="stretch",
    )
    st.caption(
        f"Beeswarm {model}, {period}: каждая точка — вклад в raw log-odds; цвет показывает квантиль значения фактора внутри объяснительной выборки, а не его исходное значение."
    )
    st.scatter_chart(
        pd.DataFrame(
            {
                "Квантиль исходного фактора": quantiles[feature.removeprefix("woe__")],
                "Вклад в raw log-odds": values[start:end, column],
            }
        ),
        x="Квантиль исходного фактора",
        y="Вклад в raw log-odds",
    )
    st.caption(
        "Dependence для выбранного фактора: квантиль вместо реального значения заявки. Положительный вклад повышает raw log-odds Bad, отрицательный снижает. Корреляции и взаимодействия ограничивают однозначную интерпретацию."
    )
    check = record["checks"][period]
    st.metric(
        "Макс. ошибка аддитивности, log-odds", f"{check['margin_max_abs_error']:.2e}"
    )
    st.caption(
        f"Baseline raw log-odds: {record['baseline_raw_log_odds']:.4f}; raw PD = sigmoid(baseline + сумма вкладов). Calibrated PD — отдельное, неаддитивное преобразование. Для M04 это точные линейные вклады, для M05/M07 — TreeSHAP."
    )
    st.info(
        "Индивидуальный синтетический профиль M04 доступен в разделе «Скоринговая карта». Для M05/M07 безопасный индивидуальный профиль здесь не рассчитывается; реальные строки объяснительной выборки не показываются."
    )
    _term("SHAP")
    _term(
        "mean absolute contribution",
        float(importance.iloc[0]["mean_absolute_log_odds_contribution"]),
        context=f"{model}, ведущий фактор, Train+Validation",
    )
    _term("baseline", record["baseline_raw_log_odds"], context=f"{model}, raw log-odds")
    _term(
        "additivity error", check["margin_max_abs_error"], context=f"{model}, {period}"
    )


def _glossary(
    data: dict | None = None,
    *,
    synthetic_values: dict[str, float] | None = None,
    synthetic_bad_rate: float | None = None,
) -> None:
    st.write(
        "Термины описывают метод исследования, а не подтверждают пригодность к промышленному решению."
    )
    groups = tuple(dict.fromkeys(guide.group for guide in GUIDES.values()))
    group = st.selectbox("Группа метрик", groups)
    names = tuple(name for name, guide in GUIDES.items() if guide.group == group)
    name = st.selectbox("Метрика", names)
    value = None
    context = "синтетическая демонстрация"
    bad_rate = synthetic_bad_rate
    if synthetic_values is not None:
        value = synthetic_values.get(name)
        if value is not None:
            st.metric(
                name, format_metric_value(name, value), help=GUIDES[name].definition
            )
        else:
            st.caption(
                "Для этой метрики в синтетическом режиме показан только учебный пример."
            )
    if data is not None:
        model = st.selectbox("Модель для пояснения", tuple(data["models"]))
        period = st.radio(
            "Период для пояснения", ("Validation", "OOT"), horizontal=True
        )
        metrics = (
            data["standard"][model]["validation"]
            if period == "Validation"
            else data["models"][model]["calibrated_metrics"]
        )
        key = {
            "ROC-AUC": "roc_auc",
            "Gini": "gini",
            "KS": "ks",
            "AP": "average_precision",
            "Lift": "lift_top_decile",
            "Brier": "brier",
            "Log Loss": "log_loss",
            "O/E": "observed_over_expected",
        }.get(name)
        value = metrics.get(key) if key else None
        bad_rate = metrics.get("bad_rate")
        if period == "OOT" and name in {
            "Approval Rate",
            "Expected Bad Rate",
            "Observed Bad Rate",
            "Expected Profit",
            "Cut-off",
            "Risk Appetite",
        }:
            policy = data["policies"]["base_policies"][model]
            value = policy[
                {
                    "Approval Rate": "approval_rate",
                    "Expected Bad Rate": "expected_approved_br",
                    "Observed Bad Rate": "observed_approved_br",
                    "Expected Profit": "expected_profit",
                    "Cut-off": "cutoff",
                    "Risk Appetite": "risk_appetite_expected_br",
                }[name]
            ]
        context = f"{model}, {period}, {'исходная' if period == 'Validation' else 'откалиброванная'} PD"
        if value is not None:
            st.metric(
                name, format_metric_value(name, value), help=GUIDES[name].definition
            )
        else:
            st.caption(
                "Для этой метрики нет сохранённого значения в выбранном контексте; учебный пример ниже синтетический."
            )
    _term(name, value, context=context, bad_rate=bad_rate)
    with st.expander("Другие термины исследования"):
        for term, (definition, meaning) in TERMS.items():
            if term not in GUIDES:
                st.markdown(f"**{term} — {definition}.** {meaning}")


def _monitoring(data: dict, manifest: dict | None) -> None:
    _intro(
        "Изменилось ли распределение риска и факторов после Train?",
        "Мониторинг отделяет ранние сигналы сдвига от метрик, требующих созревшего target.",
        "PSI/CSI 0.10/0.25 — эвристики, не автоматический повод для переобучения. Ретроспективный backtesting не равен рабочему мониторингу.",
    )
    immediate = data["monitoring"]
    import altair as alt

    heatmap = pd.DataFrame(immediate["factors"]).rename(
        columns={
            "week": "Неделя",
            "feature": "Фактор",
            "csi": "CSI",
            "status": "Статус",
        }
    )
    st.altair_chart(
        alt.Chart(heatmap)
        .mark_rect()
        .encode(
            x=alt.X("Неделя:O", title="Неделя OOT"),
            y=alt.Y("Фактор:N", title="Исходный фактор"),
            color=alt.Color("CSI:Q", title="CSI"),
            tooltip=["Неделя:O", "Фактор:N", "CSI:Q", "Статус:N"],
        )
        .properties(height=540),
        width="stretch",
    )
    st.caption(
        "Тепловая карта CSI всех исходных факторов, OOT 86–91 против Train. Чем больше CSI, тем сильнее сдвиг распределения; текстовые уровни приведены в таблице ниже."
    )
    _table(
        pd.DataFrame(immediate["pd"]).rename(
            columns={
                "model": "Модель",
                "week": "Неделя",
                "psi": "PSI",
                "status": "Статус",
                "mean_pd": "Средняя PD",
            }
        ),
        "Сдвиг распределения PD",
        "OOT 86–91 против фиксированных Train reference bins; доступно сразу.",
        "Статусы показывают величину сдвига, а не причину или доказанную потерю качества.",
    )
    alerts = pd.DataFrame(
        [row for row in immediate["factors"] if row["status"] != "Green"]
    )
    if not alerts.empty:
        _table(
            alerts.rename(
                columns={
                    "feature": "Фактор",
                    "week": "Неделя",
                    "csi": "CSI",
                    "missing_rate": "Доля пропусков",
                    "status": "Статус",
                }
            ),
            "Сигналы CSI",
            "OOT по неделям; missing и special отделены в замороженных reference bins.",
            "Для days180_256L нужен анализ источника, пропусков и изменения когорт без вывода о причине.",
        )
        st.bar_chart(alerts.pivot_table(index="week", columns="feature", values="csi"))
    weekly = pd.DataFrame(immediate["backtesting"])
    model = st.selectbox(
        "Модель для недельного backtesting", ("M04", "M05", "M07"), key="monitor_model"
    )
    subset = weekly[weekly.model == model].sort_values("week")
    st.line_chart(
        subset.set_index("week")[["observed_br", "mean_pd"]].rename(
            columns={"observed_br": "Наблюдаемая BR", "mean_pd": "Средняя PD"}
        )
    )
    _table(
        subset.rename(
            columns={
                "week": "Неделя",
                "gini": "Gini",
                "ks": "KS",
                "brier": "Brier",
                "observed_over_expected": "O/E",
            }
        ),
        "Недельный backtesting",
        "OOT 86–91; метрики, зависящие от target, доступны только после наблюдения исхода.",
        "Расхождение BR и средней PD указывает на калибровку в этой популяции; недельная вариация не объясняет причину.",
    )
    week = st.selectbox(
        "Неделя для пояснения мониторинга",
        tuple(subset.week.tolist()),
        key="monitor_explanation_week",
    )
    pd_row = next(
        row for row in immediate["pd"] if row["model"] == model and row["week"] == week
    )
    factor_row = max(
        (row for row in immediate["factors"] if row["week"] == week),
        key=lambda row: row["csi"],
    )
    weekly_row = next(
        row
        for row in immediate["backtesting"]
        if row["model"] == model and row["week"] == week
    )
    _term(
        "PSI", pd_row["psi"], context=f"{model}, неделя {week}", status=pd_row["status"]
    )
    _term(
        "CSI",
        factor_row["csi"],
        context=f"{factor_row['feature']}, неделя {week}",
        status=factor_row["status"],
    )
    _term(
        "Missing Rate",
        factor_row["missing_rate"],
        context=f"{factor_row['feature']}, неделя {week}",
    )
    _term(
        "weekly Bad Rate", weekly_row["observed_br"], context=f"{model}, неделя {week}"
    )
    _term("weekly Gini", weekly_row["gini"], context=f"{model}, неделя {week}")


def _policy(data: dict, manifest: dict | None) -> None:
    _intro(
        "Как меняются одобрения, риск и сценарная прибыль при выбранном cut-off?",
        "Порог переводит откалиброванную PD в решение APPROVE при PD ≤ cut-off.",
        "EAD=1, LGD/маржа/расходы сценарные. Наблюдаемые исходы доступны только среди размеченных; они не описывают причинный эффект выдачи.",
    )
    base = data["policies"]["base_policies"]
    failures = [model for model, row in base.items() if not row["risk_appetite_met"]]
    if failures:
        st.error(
            f"Замороженная политика нарушает лимит ожидаемой Bad Rate: {', '.join(failures)}."
        )
    else:
        st.success("Все замороженные политики соблюдают лимит ожидаемой Bad Rate.")
    frozen_table = pd.DataFrame(
        [
            {
                "Модель": model,
                "Cut-off": row["cutoff"],
                "Одобрено": row["approved"],
                "Доля одобрений": row["approval_rate"],
                "Ожидаемая BR": row["expected_approved_br"],
                "Наблюдаемая BR": row["observed_approved_br"],
                "Ожидаемая прибыль, ед.": row["expected_profit"],
                "Лимит соблюдён": row["risk_appetite_met"],
            }
            for model, row in base.items()
        ]
    )
    _table(
        frozen_table,
        "Замороженные базовые политики",
        "OOT 86–91; cut-off выбран до открытия OOT, здесь не переоптимизируется.",
        (
            "Наблюдаемая Bad Rate ниже лимита у нарушивших моделей не отменяет превышение лимита ожидаемой Bad Rate."
            if failures
            and all(
                base[m]["observed_approved_br"] < base[m]["risk_appetite_expected_br"]
                for m in failures
            )
            else "Решение о соблюдении лимита принимается по ожидаемой, а не наблюдаемой BR."
        ),
    )
    st.subheader("Сценарный калькулятор")
    cohort = st.radio(
        "Популяция",
        ("Разработка политики 84–85", "OOT 86–91 · post-hoc"),
        horizontal=True,
    )
    model = st.selectbox("Модель", tuple(base))
    frozen = base[model]
    cutoff = st.number_input(
        "Порог откалиброванной PD",
        min_value=0.0,
        max_value=1.0,
        value=float(frozen["cutoff"]),
        step=0.001,
        format="%.6f",
    )
    lgd = st.number_input(
        "LGD — сценарная доля потерь",
        min_value=0.0,
        max_value=1.0,
        value=float(frozen["lgd"]),
        step=0.05,
    )
    margin = st.number_input(
        "Маржа", min_value=0.0, max_value=1.0, value=float(frozen["margin"]), step=0.05
    )
    costs = st.number_input(
        "Расходы / EAD",
        min_value=0.0,
        max_value=1.0,
        value=float(frozen["costs"]),
        step=0.01,
    )
    appetite = st.number_input(
        "Лимит ожидаемой Bad Rate одобренных",
        min_value=0.0,
        max_value=1.0,
        value=float(frozen["risk_appetite_expected_br"]),
        step=0.01,
    )
    if cohort.startswith("OOT"):
        st.warning(
            "POST-HOC: изменение параметров на просмотренном OOT — исследовательский сценарий, не новая независимая оценка и не изменение замороженной политики."
        )
        prediction_path = (
            ROOT
            / "data/processed/oot_validation"
            / data["oot"]["run_hash"]
            / f"{model}.predictions.parquet"
        )
        expected_sha = data["models"][model]["prediction_sha256"]
    else:
        st.info(
            "Недели 84–85 использовались для разработки правил; это не независимая оценка."
        )
        prediction_path = (
            ROOT
            / "data/processed/calibration_standard"
            / CALIBRATION_RUNS[model]
            / f"{model}.predictions.parquet"
        )
        expected_sha = data["calibration"][model]["artifact_sha256"][
            f"{model}.predictions.parquet"
        ]
    from credit_risk.compute import sha256_file

    if sha256_file(prediction_path) != expected_sha:
        raise ValueError("Изменён сохранённый файл прогнозов")
    prediction = pd.read_parquet(prediction_path)
    if cohort.startswith("OOT"):
        y = prediction.target.to_numpy()
        p = prediction.calibrated_pd.to_numpy()
    else:
        selection = prediction.partition == "selection"
        y = prediction.loc[selection, "target"].to_numpy()
        p = prediction.loc[selection, "selected_pd"].to_numpy()
    result = apply_frozen_policy(
        y, p, cutoff=cutoff, lgd=lgd, margin=margin, costs=costs, appetite=appetite
    )
    _table(
        pd.DataFrame(
            [
                {
                    "Одобрено": result["approved"],
                    "Доля одобрений": result["approval_rate"],
                    "Ожидаемая BR": result["expected_approved_br"],
                    "Наблюдаемая BR": result["observed_approved_br"],
                    "Ожидаемые потери, ед.": result["expected_loss"],
                    "Ожидаемая прибыль, ед.": result["expected_profit"],
                }
            ]
        ),
        "Результат сценария",
        "Откалиброванная PD; EAD=1. При нуле одобрений BR не определена.",
        risk_message(result["risk_appetite_met"]),
    )
    if not result["risk_appetite_met"]:
        st.error("Выбранный сценарий нарушает лимит ожидаемой Bad Rate одобренных.")
    st.latex(
        r"EL=\sum_{approved} PD_i\,LGD\,EAD;\quad Profit_{exp}=\sum_{approved}[(1-PD_i)Margin-PD_iLGD-Costs]"
    )
    st.caption(
        "Точка безубыточности зависит от сценарных LGD/маржи/расходов; результат не выражен в реальных деньгах."
    )
    breakeven = (margin - costs) / (margin + lgd) if margin + lgd > 0 else None
    st.metric(
        "Безубыточная PD одной условной выдачи",
        f"{breakeven:.2%}"
        if breakeven is not None and breakeven >= 0
        else "Нет положительного порога",
    )
    st.caption(
        "Это порог неотрицательного ожидаемого вклада одной выдачи при заданных сценарных параметрах; портфельный risk appetite проверяется отдельно."
    )
    grid = np.unique(np.quantile(p, np.linspace(0, 1, 16)))
    frontier = [
        apply_frozen_policy(
            y,
            p,
            cutoff=float(t),
            lgd=lgd,
            margin=margin,
            costs=costs,
            appetite=appetite,
        )
        for t in grid
    ]
    curve = pd.DataFrame(
        [
            {
                "Порог PD": t,
                "Доля одобрений": r["approval_rate"],
                "Ожидаемая BR": r["expected_approved_br"],
                "Ожидаемые потери": r["expected_loss"],
                "Ожидаемая прибыль": r["expected_profit"],
            }
            for t, r in zip(grid, frontier, strict=True)
        ]
    )
    st.line_chart(curve.set_index("Порог PD")[["Доля одобрений", "Ожидаемая BR"]])
    st.scatter_chart(curve, x="Доля одобрений", y="Ожидаемая BR")
    st.line_chart(
        curve.set_index("Порог PD")[["Ожидаемые потери", "Ожидаемая прибыль"]]
    )
    st.caption(
        "Сценарная чувствительность на той же популяции; равные PD не делятся между решениями. Кривые не меняют замороженный cut-off."
    )
    policy_metric = st.selectbox(
        "Показатель сценария для пояснения",
        (
            "PD",
            "LGD",
            "EAD",
            "EL",
            "Approval Rate",
            "Expected Bad Rate",
            "Observed Bad Rate",
            "Expected Profit",
            "Cut-off",
            "Risk Appetite",
        ),
        key="policy_explanation_metric",
    )
    policy_values = {
        "PD": result["expected_approved_br"],
        "LGD": lgd,
        "EAD": 1.0,
        "Approval Rate": result["approval_rate"],
        "Expected Bad Rate": result["expected_approved_br"],
        "Observed Bad Rate": result["observed_approved_br"],
        "EL": result["expected_loss"],
        "Expected Profit": result["expected_profit"],
        "Cut-off": cutoff,
        "Risk Appetite": appetite,
    }
    _term(
        policy_metric,
        policy_values[policy_metric],
        context=f"{model}, {cohort}, текущий сценарий{' (средняя PD одобренных)' if policy_metric == 'PD' else ''}",
        appetite=appetite,
    )


def main() -> None:
    st.set_page_config(page_title="Исследование кредитного риска", layout="wide")
    st.title("Кредитный риск · исследовательская панель")
    mode = st.sidebar.radio(
        "Режим", ("Синтетическая демонстрация", "Проверенные локальные результаты")
    )
    section = st.sidebar.selectbox("Раздел", SECTIONS)
    st.sidebar.caption(
        "Светлая и тёмная темы наследуются из настроек Streamlit. Результаты v1.0 — RESEARCH ONLY."
    )
    if mode == "Синтетическая демонстрация":
        _demo(section)
        return
    try:
        data = load_report_data(ROOT)
        report_manifest = load_verified_report_manifest(ROOT, data)
        data["extra"] = verified_diagnostics(ROOT, data["freeze"])
        sections = {
            "Обзор проекта": _overview,
            "Данные и EDA": _data_eda,
            "Признаки и WoE": _features,
            "Сравнение моделей": _models,
            "Скоринговая карта": _scorecard,
            "Калибровка PD": _calibration,
            "Валидация моделей": _validation,
            "Интерпретация моделей": _interpretation,
            "Мониторинг": _monitoring,
            "Кредитная политика": _policy,
            "Словарь терминов": lambda data, _: _glossary(data),
        }
        sections[section](data, report_manifest)
    except (FileNotFoundError, KeyError, ValueError, OSError, ImportError) as error:
        st.error(
            "Проверенные локальные артефакты отсутствуют, повреждены или несовместимы. Раздел недоступен; синтетический режим остаётся доступен."
        )
        st.caption(f"Диагностика: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
