# Аналитические notebooks v1.1

Это учебный, read-only слой поверх сохранённого исследовательского релиза v1.0. Исходные notebooks не содержат outputs; исполненные копии с локальными исследовательскими значениями находятся только в Git-ignored `dist/analysis_v1_1/executed/`. Исторические notebooks 01–08 и Colab notebook сохранены без изменений.

| № | Вопрос | Методы | Артефакты и фактическая проверка |
|---|---|---|---|
| 01 | Как проверены источник, target и разделение? | Split, Wilson CI, недели | Split/audit manifests; SHA источника, строки, ключи |
| 02 | Как выглядят факторы и cohort shift? | EDA, NULL, Pearson | Train из проверенного Parquet; размеры, описания registry |
| 03 | Как получены факторы и lineage? | SQL-формулы, schema | Metadata builder, registry, mart; SHA, схема и whitelist |
| 04 | Что делает логистическая регрессия? | Sigmoid, коэффициенты | M01/M02 bundles; SHA, схема Pipeline, metrics |
| 05 | Как связаны WoE, IV, score и PD? | Ручной WoE/IV, PDO, VIF | M03/M04 diagnostics и bundle; SHA, аддитивность score |
| 06 | Что сравнивается у бустингов? | Деревья, ROC/PR, importance | M05/M07 bundles; SHA, прогнозы, сохранённые metrics |
| 07 | Как выбиралась калибровка? | Brier, Log Loss, reliability | Calibration selection и OOT; freeze/manifest verification |
| 08 | Как трактовать validation и CI? | AUC, CAP, bootstrap | STANDARD/OOT metrics, прогнозы и CI; SHA прогнозов |
| 09 | Как измерять PSI/CSI и качество? | Train bins, weekly backtest | Frozen reference, monitoring; SHA reference |
| 10 | Как работает кредитная политика? | Ties, EL, profit, appetite | Frozen policy, OOT; SHA сценариев, cut-off без оптимизации |
| 11 | Какие выводы подтверждены? | Синтез ranking, PD, policy | Verified release artifacts; freeze/OOT IDs, отсутствие Champion |

Каждый notebook начинается с исследовательского вопроса, обращается к проверенным локальным артефактам и поясняет ограничения. В notebooks 03–10 математические и модельные понятия дополнены явно синтетическими расчётами; 01–02 посвящены аудиту и EDA, 11 — синтезу выводов. На реальных кредитных данных fit не запускается. Выполнение `credit_risk.report.load_report_data` проверяет исторические SHA. Это post-OOT historical verification для аналитического чтения, не strict pre-OOT gate нового эксперимента.

Откройте исходные notebooks в VS Code с локальным kernel `credit-risk` (Python 3.12). Используются уже установленные проектные библиотеки: pandas, NumPy, matplotlib, scikit-learn, pyarrow, PyYAML, joblib, CatBoost/XGBoost для загрузки bundles, IPython и `jupyter_client` для командного исполнения. Новые зависимости не нужны. Рекомендуемый порядок — 01→11. Из корня проекта:

```bash
conda run -n credit-risk python scripts/execute_analysis_notebooks.py
```

Команда последовательно запускает 11 локальных kernels и сохраняет исполненные копии в `dist/`. Можно ограничить диапазон `--start 7 --end 8`. Нужны локальные исследовательские артефакты v1.0 и сохранённый metadata rebuild; при их отсутствии выполнение останавливается с сообщением о недостающем файле. Синтетические примеры в тексте независимы от этих артефактов. Для публикации нужны отдельная проверка прав и проверка исходников/outputs: метрики и визуализации на реальных данных здесь намеренно не включены в исходные notebooks.

Разделение: Train 50–71, Validation 72–80, calibration fit 81–83, selection/policy 84–85, OOT 86–91. Результаты OOT не меняют frozen модели и cut-off. Исследование не подтверждает production readiness, а показатели экономики являются сценарными.
