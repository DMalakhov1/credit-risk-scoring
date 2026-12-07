"""Read-only, chunked v1.1 diagnostics of frozen v1.0 scorecard and PD."""

# ruff: noqa: E501  # Long Russian prose is kept intact in the local report.

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
import scipy
import yaml
from threadpoolctl import threadpool_limits

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from credit_risk.calibration import reliability  # noqa: E402
from credit_risk.compute import (  # noqa: E402
    atomic_json,
    package_versions,
    sha256_file,
    stable_hash,
)
from credit_risk.development_freeze import CALIBRATION_RUNS  # noqa: E402
from credit_risk.diagnostics import (  # noqa: E402
    aligned_oot_predictions,
    calibration_summary,
    point_decomposition,
    score_errors,
)
from credit_risk.report import OOT_RUN, STANDARD_RUNS, load_report_data  # noqa: E402
from credit_risk.scorecard import score_scale  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dist/task024"
MODELS = ("M04", "M05", "M07")


def _read_config() -> dict:
    config = yaml.safe_load((ROOT / "configs/task024_diagnostics.yaml").read_text())
    if (
        set(config) != {"chunk_size", "score_abs_tolerance", "pd_abs_tolerance"}
        or not 1 <= config["chunk_size"] <= 10000
        or not 0 < config["score_abs_tolerance"] <= 1e-8
        or not 0 < config["pd_abs_tolerance"] <= 1e-11
    ):
        raise ValueError("Invalid TASK-024 diagnostic limits")
    return config


def _require_hash(path: Path, expected: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"Artifact hash differs: {path.name}")
    return actual


def _scorecard_preflight(data: dict, config: dict) -> tuple[object, dict, dict]:
    directory = ROOT / STANDARD_RUNS["M04"]
    manifest = json.loads((directory / "manifest.json").read_text())
    card = data["scorecard"]
    metadata = data["standard"]["M04"]
    names = data["freeze"]["input_schema"]
    selected = metadata["output_feature_names"]
    factor, offset = score_scale()
    if (
        card["selected_feature_names"] != selected
        or len(selected) != 21
        or manifest["feature_names"] != names
        or card["base_score"] != 600
        or card["base_good_bad_odds"] != 20
        or card["pdo"] != 50
        or not math.isclose(card["factor"], factor, abs_tol=1e-12)
        or not math.isclose(card["offset"], offset, abs_tol=1e-12)
    ):
        raise ValueError("Frozen scorecard scale or feature order differs")
    model_path = directory / "M04.joblib"
    _require_hash(model_path, metadata["model_sha256"])
    model = joblib.load(model_path)
    clf = model.named_steps["classifier"]
    coefficients = np.asarray(clf.coef_[0], dtype=float)
    if (
        model.feature_names_in_.tolist() != names
        or set(metadata["coefficients"]["by_feature"]) != set(selected)
        or not np.allclose(
            coefficients,
            [metadata["coefficients"]["by_feature"][name] for name in selected],
            rtol=0,
            atol=1e-14,
        )
        or not math.isclose(
            float(clf.intercept_[0]),
            metadata["coefficients"]["intercept"],
            rel_tol=0,
            abs_tol=1e-14,
        )
        or not math.isclose(
            card["base_points"],
            offset - factor * float(clf.intercept_[0]),
            rel_tol=0,
            abs_tol=config["score_abs_tolerance"],
        )
    ):
        raise ValueError("Frozen logistic coefficients, base points or schema differ")
    return model, card, manifest


def _score_period(
    data: dict, model, card: dict, manifest: dict, period: str, config: dict
) -> dict:
    start = time.perf_counter()
    process = psutil.Process()
    peak = process.memory_info().rss
    names = data["freeze"]["input_schema"]
    selected = card["selected_feature_names"]
    clf = model.named_steps["classifier"]
    if period == "Validation":
        mart_path = ROOT / "data/processed/feature_mart_validation.parquet"
        pred_path = ROOT / STANDARD_RUNS["M04"] / "M04.validation_predictions.parquet"
        expected = manifest["validation_rows"]
        weeks = set(range(72, 81))
        _require_hash(mart_path, manifest["data_hashes"]["validation_mart"])
        _require_hash(
            pred_path, data["standard"]["M04"]["prediction_sha256"]["validation"]
        )
        ordered_ids = pd.read_parquet(mart_path, columns=["case_id"]).case_id
        if (
            ordered_ids.isna().any()
            or not ordered_ids.is_unique
            or stable_hash(ordered_ids.tolist()) != manifest["validation_case_id_hash"]
        ):
            raise ValueError(
                "Validation case_id order differs from frozen M04 manifest"
            )
        prediction = pd.read_parquet(pred_path)
        if not np.array_equal(prediction.row_index, np.arange(expected)):
            raise ValueError("Validation row_index differs from frozen mart order")
    elif period == "OOT":
        mart_path = ROOT / "data/processed/feature_mart_oot.parquet"
        pred_path = (
            ROOT / "data/processed/oot_validation" / OOT_RUN / "M04.predictions.parquet"
        )
        expected = data["oot"]["rows"]
        weeks = set(range(86, 92))
        _require_hash(mart_path, data["oot"]["oot_mart_sha256"])
        _require_hash(pred_path, data["oot"]["artifact_sha256"][pred_path.name])
        prediction = pd.read_parquet(pred_path)
        if prediction.case_id.isna().any() or not prediction.case_id.is_unique:
            raise ValueError("OOT prediction case_id is not unique")
        keyed_prediction = prediction.set_index("case_id")
    else:
        raise ValueError("Unknown diagnostic period")
    if len(prediction) != expected or pq.read_metadata(mart_path).num_rows != expected:
        raise ValueError("Frozen period row count differs")
    errors: dict[str, list[np.ndarray]] = {}
    checked = 0
    seen: set[int] = set()
    missing_rows = 0
    special_minus_one_rows = 0
    parquet = pq.ParquetFile(mart_path)
    for batch in parquet.iter_batches(
        batch_size=config["chunk_size"],
        columns=["case_id", "WEEK_NUM", "target", *names],
    ):
        mart = batch.to_pandas()
        end = checked + len(mart)
        if not set(mart.WEEK_NUM).issubset(weeks):
            raise ValueError("Mart contains weeks outside frozen period")
        if period == "Validation":
            aligned = prediction.iloc[checked:end]
            if (
                not np.array_equal(
                    mart.case_id.to_numpy(), ordered_ids.iloc[checked:end].to_numpy()
                )
                or not np.array_equal(aligned.WEEK_NUM, mart.WEEK_NUM)
                or not np.array_equal(aligned.target, mart.target)
            ):
                raise ValueError("Validation key-anchored row, week or target differs")
            saved_raw = aligned.probability_bad.to_numpy(dtype=float)
            saved_score = None
        else:
            if mart.case_id.duplicated().any():
                raise ValueError("OOT mart contains duplicate case_id")
            if seen.intersection(mart.case_id):
                raise ValueError("OOT mart case_id repeats across chunks")
            seen.update(mart.case_id)
            if not mart.case_id.isin(keyed_prediction.index).all():
                raise ValueError("OOT prediction is missing mart case_id")
            aligned = aligned_oot_predictions(
                mart, keyed_prediction.loc[mart.case_id].reset_index()
            )
            saved_raw = aligned.raw_pd.to_numpy(dtype=float)
            saved_score = aligned.raw_score.to_numpy(dtype=float)
        x = mart[names]
        missing_rows += int(x.isna().any(axis=1).sum())
        special_minus_one_rows += int(x.eq(-1).any(axis=1).sum())
        woe = model[:-1].transform(x)
        decomposition = point_decomposition(
            woe, selected, clf.coef_[0], float(clf.intercept_[0]), card
        )
        inferred = model.predict_proba(x)[:, 1]
        chunk_errors = score_errors(
            decomposition, saved_raw, inferred, card, saved_score
        )
        for key, values in chunk_errors.items():
            tolerance = (
                config["pd_abs_tolerance"]
                if key.startswith("pd_")
                else config["score_abs_tolerance"]
            )
            if not np.isfinite(values).all() or float(values.max()) > tolerance:
                raise ValueError(
                    f"{period} {key} exceeds fixed tolerance at row {checked}"
                )
            errors.setdefault(key, []).append(values)
        checked = end
        peak = max(peak, process.memory_info().rss)
    if checked != expected or (period == "OOT" and len(seen) != len(prediction)):
        raise ValueError("Not all frozen rows or case_id were verified")
    statistics = {}
    for name, chunks in errors.items():
        values = np.concatenate(chunks)
        tolerance = (
            config["pd_abs_tolerance"]
            if name.startswith("pd_")
            else config["score_abs_tolerance"]
        )
        statistics[name] = {
            "max": float(values.max()),
            "mean": float(values.mean()),
            "p99": float(np.quantile(values, 0.99)),
            "violations": int((values > tolerance).sum()),
            "tolerance": tolerance,
        }
    return {
        "period": period,
        "population_rows": expected,
        "checked_rows": checked,
        "skipped_rows": expected - checked,
        "chunk_size": config["chunk_size"],
        "missing_input_rows": missing_rows,
        "special_minus_one_rows": special_minus_one_rows,
        "elapsed_seconds": time.perf_counter() - start,
        "sampled_peak_rss_bytes": peak,
        "artifact_sha256": {
            str(mart_path.relative_to(ROOT)): sha256_file(mart_path),
            str(pred_path.relative_to(ROOT)): sha256_file(pred_path),
        },
        "errors": statistics,
        "key_alignment": (
            "manifest-anchored mart case_id order plus saved row_index, week, target"
            if period == "Validation"
            else "case_id join plus week, target and exhaustive key coverage"
        ),
    }


def _synthetic_profiles(data: dict, model, card: dict) -> list[dict]:
    names = data["freeze"]["input_schema"]
    profiles = pd.DataFrame(0.0, index=range(5), columns=names)
    profiles.loc[1, "maxdbddpdlast1m_3658939P"] = np.nan
    profiles.loc[1, "dpd_last1m_missing"] = 1
    profiles.loc[2, "maxdbddpdlast1m_3658939P"] = -1
    profiles.loc[2, "dpd_last1m_minus_one"] = 1
    boundary = next(
        row["upper_bound"]
        for row in card["bin_points"]["credamount_770A"]
        if row["upper_bound"] is not None
    )
    profiles.loc[3, "credamount_770A"] = np.nextafter(boundary, -np.inf)
    profiles.loc[4, "credamount_770A"] = boundary
    profiles.loc[3:4, "log1p_requested_amount"] = np.log1p(
        profiles.loc[3:4, "credamount_770A"]
    )
    labels = [
        "regular",
        "missing",
        "special_minus_one",
        "below_boundary",
        "at_boundary",
    ]
    woe = model[:-1].transform(profiles)
    clf = model.named_steps["classifier"]
    decomposition = point_decomposition(
        woe,
        card["selected_feature_names"],
        clf.coef_[0],
        float(clf.intercept_[0]),
        card,
    )
    raw = model.predict_proba(profiles)[:, 1]
    errors = score_errors(decomposition, raw, raw, card)
    if any(float(values.max()) > 1e-10 for values in errors.values()):
        raise ValueError("Synthetic profile score decomposition differs")
    amount_column = card["selected_feature_names"].index("woe__credamount_770A")
    dpd_column = card["selected_feature_names"].index("woe__maxdbddpdlast1m_3658939P")
    if (
        decomposition["points"][3, amount_column]
        == decomposition["points"][4, amount_column]
        or decomposition["points"][1, dpd_column]
        == decomposition["points"][2, dpd_column]
    ):
        raise ValueError("Synthetic boundary or missing/special bins did not separate")
    bundle_path = (
        ROOT
        / "data/processed/calibration_standard"
        / CALIBRATION_RUNS["M04"]
        / "M04.bundle.joblib"
    )
    _require_hash(
        bundle_path,
        data["freeze"]["models_and_calibrators"]["M04"]["bundle_sha256"],
    )
    calibrated = joblib.load(bundle_path).predict_proba(profiles)[:, 1]
    return [
        {
            "profile": label,
            "synthetic_only": True,
            "raw_score": float(decomposition["point_sum"][i]),
            "raw_pd": float(raw[i]),
            "calibrated_pd": float(calibrated[i]),
            "base_points": float(card["base_points"]),
            "factor_points": {
                name: float(decomposition["points"][i, j])
                for j, name in enumerate(card["selected_feature_names"])
            },
        }
        for i, label in enumerate(labels)
    ]


def _calibration(data: dict, eps: float) -> tuple[list[dict], list[dict]]:
    rows = []
    curves = []
    edges = yaml.safe_load((ROOT / "configs/calibration_standard.yaml").read_text())[
        "reliability_bin_edges"
    ]
    process = psutil.Process()
    for model in MODELS:
        cal_dir = ROOT / "data/processed/calibration_standard" / CALIBRATION_RUNS[model]
        cal_path = cal_dir / f"{model}.predictions.parquet"
        _require_hash(
            cal_path, data["calibration"][model]["artifact_sha256"][cal_path.name]
        )
        selection = pd.read_parquet(cal_path)
        selection = selection.loc[selection.partition.eq("selection")]
        if (
            len(selection) != data["calibration"][model]["counts"]["selection"]["rows"]
            or set(selection.WEEK_NUM) != {84, 85}
            or not selection.case_id.is_unique
        ):
            raise ValueError(f"{model} calibration selection identity differs")
        chosen = data["calibration"][model]["chosen_method"]
        if not np.array_equal(selection.selected_pd, selection[f"{chosen}_pd"]):
            raise ValueError(f"{model} selected PD differs from frozen method")
        oot_path = (
            ROOT
            / "data/processed/oot_validation"
            / OOT_RUN
            / f"{model}.predictions.parquet"
        )
        _require_hash(oot_path, data["oot"]["artifact_sha256"][oot_path.name])
        oot = pd.read_parquet(oot_path)
        if (
            len(oot) != data["oot"]["rows"]
            or set(oot.WEEK_NUM) != set(range(86, 92))
            or not oot.case_id.is_unique
        ):
            raise ValueError(f"{model} OOT identity differs")
        for period, frame, calibrated_column in (
            ("Calibration selection", selection, "selected_pd"),
            ("OOT", oot, "calibrated_pd"),
        ):
            for kind, column in (("raw", "raw_pd"), ("calibrated", calibrated_column)):
                start = time.perf_counter()
                y = frame.target.to_numpy()
                p = frame[column].to_numpy()
                summary = calibration_summary(y, p, eps=eps)
                saved = (
                    data["calibration"][model]["comparison"][
                        "raw" if kind == "raw" else chosen
                    ]
                    if period == "Calibration selection"
                    else data["models"][model][f"{kind}_metrics"]
                )
                saved_line = (
                    saved["calibration_line"]
                    if period == "Calibration selection"
                    else data["models"][model][f"{kind}_calibration_line"]
                )
                for metric in ("brier", "log_loss", "observed_over_expected"):
                    if not math.isclose(
                        summary[metric], saved[metric], rel_tol=0, abs_tol=1e-10
                    ):
                        raise ValueError(
                            f"{model} {period} {kind} saved {metric} differs"
                        )
                for output_key, saved_key in (
                    ("free_intercept", "intercept"),
                    ("free_slope", "slope"),
                ):
                    if not math.isclose(
                        summary[output_key],
                        saved_line[saved_key],
                        rel_tol=0,
                        abs_tol=1e-7,
                    ):
                        raise ValueError(f"{model} {period} {kind} free line differs")
                diagnostic = reliability(y, p, edges)
                if sum(bin_row["count"] for bin_row in diagnostic) != len(frame):
                    raise ValueError("Reliability bin counts differ")
                rows.append(
                    {
                        "model": model,
                        "period": period,
                        "pd_kind": kind,
                        "chosen_method": chosen,
                        "clip_epsilon": eps,
                        "elapsed_seconds": time.perf_counter() - start,
                        "sampled_rss_bytes": process.memory_info().rss,
                        "prediction_path": str(
                            (
                                cal_path
                                if period == "Calibration selection"
                                else oot_path
                            ).relative_to(ROOT)
                        ),
                        "prediction_sha256": sha256_file(
                            cal_path if period == "Calibration selection" else oot_path
                        ),
                        **summary,
                    }
                )
                curves.append(
                    {
                        "model": model,
                        "period": period,
                        "pd_kind": kind,
                        "bins": diagnostic,
                    }
                )
    return rows, curves


def _plots(
    score_rows: list[dict], calibration_rows: list[dict], curves: list[dict]
) -> None:
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.2})
    frame = pd.DataFrame(calibration_rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, period in zip(axes, ("Calibration selection", "OOT")):
        subset = frame.loc[frame.period.eq(period)]
        labels = (
            subset.model
            + " "
            + subset.pd_kind.map({"raw": "исходная", "calibrated": "калиброванная"})
        )
        x = np.arange(len(subset))
        axis.bar(x - 0.18, subset.fixed_slope_alpha, width=0.36, label="α при β=1")
        axis.bar(x + 0.18, subset.free_intercept, width=0.36, label="α при свободном β")
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xticks(x, labels, rotation=35, ha="right")
        axis.set(
            title=("Выбор калибратора (84–85)" if period != "OOT" else "OOT (86–91)"),
            ylabel="Сдвиг на logit-шкале",
        )
        axis.legend()
    fig.suptitle("Калибровка: фиксированный и свободный наклон дают разные α")
    fig.tight_layout()
    fig.savefig(OUTPUT / "calibration_intercepts.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(11, 12))
    for i, model in enumerate(MODELS):
        for j, period in enumerate(("Calibration selection", "OOT")):
            axis = axes[i, j]
            upper = 0.2
            for kind, color in (("raw", "#7f8c8d"), ("calibrated", "#2980b9")):
                bins = next(
                    item["bins"]
                    for item in curves
                    if item["model"] == model
                    and item["period"] == period
                    and item["pd_kind"] == kind
                )
                points = [
                    row
                    for row in bins
                    if row["count"] and row["observed_br"] is not None
                ]
                x_values = [row["mean_pd"] for row in points]
                y_values = [row["observed_br"] for row in points]
                axis.plot(
                    x_values,
                    y_values,
                    label="Исходная PD" if kind == "raw" else "Калиброванная PD",
                    color=color,
                )
                axis.scatter(
                    x_values,
                    y_values,
                    s=[max(20, min(160, row["count"] ** 0.5 * 2)) for row in points],
                    color=color,
                    alpha=0.8,
                )
                upper = max(upper, *x_values, *y_values)
            axis.plot(
                [0, upper], [0, upper], color="black", linestyle="--", label="Идеал"
            )
            axis.set(
                title=f"{model} · {'Выбор (84–85)' if period != 'OOT' else 'OOT (86–91)'}",
                xlabel="Средняя PD (размер точки ∝ числу заявок)",
                ylabel="Наблюдаемая BR",
            )
            axis.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "calibration_reliability.png", dpi=150)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(8, 4))
    labels = []
    values = []
    for row in score_rows:
        for key in ("score_additivity", "score_from_saved_pd", "saved_raw_score"):
            if key in row["errors"]:
                translated = {
                    "score_additivity": "аддитивность",
                    "score_from_saved_pd": "score из сохранённой PD",
                    "saved_raw_score": "сохранённый raw score",
                }[key]
                labels.append(f"{row['period']} · {translated}")
                values.append(row["errors"][key]["max"])
    axis.barh(labels, values, color="#2980b9")
    axis.set(title="Максимальная абсолютная ошибка score (баллы)", xlabel="Баллы")
    fig.tight_layout()
    fig.savefig(OUTPUT / "scorecard_error.png", dpi=150)
    plt.close(fig)


def _verification_markdown(
    data: dict,
    score_rows: list[dict],
    calibration_rows: list[dict],
    profiles: list[dict],
    config: dict,
    eps: float,
) -> str:
    lines = [
        "# TASK-024 — локальная диагностика v1.0",
        "",
        f"Freeze `{data['freeze']['freeze_id']}`, OOT `{data['oot']['run_hash']}`. Только чтение frozen артефактов; оценки calibration line — вспомогательная диагностика, не новая калибровка.",
        "",
        f"Chunk size {config['chunk_size']}; заранее установленные допуски: score {config['score_abs_tolerance']:.0e} балла, PD {config['pd_abs_tolerance']:.0e}; clipping PD для calibration {eps:.0e}.",
        "",
        "## Аддитивность непрерывной скоркарты",
        "",
        "| Период | Строк | Проверено | Пропущено | Max additivity | Max score↔saved PD | Max inverse PD | Время, с | Peak RSS, GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in score_rows:
        e = row["errors"]
        lines.append(
            f"| {row['period']} | {row['population_rows']} | {row['checked_rows']} | {row['skipped_rows']} | "
            f"{e['score_additivity']['max']:.3e} | {e['score_from_saved_pd']['max']:.3e} | "
            f"{e['pd_inverse']['max']:.3e} | {row['elapsed_seconds']:.1f} | "
            f"{row['sampled_peak_rss_bytes'] / 2**30:.2f} |"
        )
    lines.extend(
        [
            "",
            "Validation: исходный prediction file хранит `row_index`, не `case_id`; соответствие подтверждено frozen hash порядка `case_id` витрины, полным диапазоном `row_index`, совпадением week/target и SHA входов. OOT сопоставлен напрямую по уникальному `case_id`.",
            "",
            "Исторический scorecard использует непрерывные баллы: Factor=PDO/ln(2), Offset=BaseScore−Factor×ln(BaseOdds). Удвоение Good:Bad odds прибавляет 50 баллов; более высокий PD снижает score. Raw score восстанавливает raw PD, а не calibrated PD.",
            "",
            "## Синтетические индивидуальные профили",
            "",
            "| Профиль | Raw score | Raw PD | Calibrated PD | Вклад суммы факторов |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for profile in profiles:
        lines.append(
            f"| {profile['profile']} | {profile['raw_score']:.3f} | "
            f"{profile['raw_pd']:.5f} | {profile['calibrated_pd']:.5f} | "
            f"{sum(profile['factor_points'].values()):.3f} |"
        )
    lines.extend(
        [
            "",
            "Профили созданы искусственно; missing, special −1 и соседние значения границы интервала дают проверяемые отдельные bin points. Все 21 индивидуальный вклад сохранён в `synthetic_profiles.json`. Калиброванная PD приведена отдельно и не меняет исторический raw score.",
            "",
            "## Калибровка",
            "",
            "| Модель | Период | PD | Fixed α (β=1) | Free α | Free β | BR | Mean PD | O/E | Brier | Log Loss |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in calibration_rows:
        lines.append(
            f"| {row['model']} | {row['period']} | {row['pd_kind']} | "
            f"{row['fixed_slope_alpha']:.4f} | {row['free_intercept']:.4f} | "
            f"{row['free_slope']:.4f} | {row['observed_br']:.4f} | {row['mean_pd']:.4f} | "
            f"{row['observed_over_expected']:.4f} | {row['brier']:.5f} | {row['log_loss']:.5f} |"
        )
    oot_calibrated = [
        row
        for row in calibration_rows
        if row["period"] == "OOT" and row["pd_kind"] == "calibrated"
    ]
    negative_fixed = sum(row["fixed_slope_alpha"] < 0 for row in oot_calibrated)
    sign_disagreement = sum(
        row["fixed_slope_alpha"] * row["free_intercept"] < 0 for row in oot_calibrated
    )
    lines.extend(
        [
            "",
            "Fixed α решает Σ[sigmoid(α+logit(PD))−target]=0 при β=1. Положительный α означает необходимость повысить прогнозируемые odds для соответствия наблюдаемому числу Bad; отрицательный — понизить. Free α и β оценены совместно: их α может иметь иной знак из-за изменённого slope и распределения logit(PD). O/E сравнивает суммы событий и PD на вероятностной шкале и не заменяет intercept.",
            f"На OOT калиброванных PD fixed α отрицателен у {negative_fixed} из {len(oot_calibrated)} моделей; знак fixed α и free α различается у {sign_disagreement}. В этой популяции это согласуется с завышением среднего PD относительно наблюдаемой BR, но не устанавливает причину.",
            "",
            "Selection 84–85 — development, не независимая оценка. OOT 86–91 — post-hoc диагностика заранее замороженных моделей; полученные α/β не применялись к прогнозам. Причины смещения не установлены; target maturity и point-in-time availability остаются неизвестными.",
            "",
            "Графики: `scorecard_error.png`, `calibration_intercepts.png`, `calibration_reliability.png`. Синтетические индивидуальные вклады: `synthetic_profiles.json`; реальные индивидуальные заявки не выводились.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    config = _read_config()
    available = psutil.virtual_memory().available
    if available < 2 * 2**30:
        raise RuntimeError(f"Available RAM below 2 GiB: {available / 2**30:.2f} GiB")
    if psutil.disk_usage(ROOT).free < 1 * 2**30:
        raise RuntimeError("Free disk below 1 GiB")
    data = load_report_data(
        ROOT
    )  # historical verification before joblib/load or protected rows
    calibration_config_path = ROOT / "configs/calibration_standard.yaml"
    eps = float(
        yaml.safe_load(calibration_config_path.read_text())["probability_clip_eps"]
    )
    if not 0 < eps < 0.01:
        raise ValueError("Frozen clipping policy invalid")
    model, card, manifest = _scorecard_preflight(data, config)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    score_rows = []
    with threadpool_limits(limits=2):
        for period in ("Validation", "OOT"):
            row = _score_period(data, model, card, manifest, period, config)
            score_rows.append(row)
            atomic_json(
                OUTPUT / "scorecard_integrity.json",
                {"periods": score_rows, "config": config},
            )
            print(
                period,
                row["checked_rows"],
                "max additivity",
                row["errors"]["score_additivity"]["max"],
            )
        profiles = _synthetic_profiles(data, model, card)
        calibration_rows, curves = _calibration(data, eps)
    atomic_json(OUTPUT / "synthetic_profiles.json", {"profiles": profiles})
    sources = {
        name: sha256_file(ROOT / name)
        for name in (
            "configs/task024_diagnostics.yaml",
            "configs/calibration_standard.yaml",
            "src/credit_risk/diagnostics.py",
            "scripts/run_task024_diagnostics.py",
            "data/processed/p3_standard/0c9ece194f8f25e2/M04.scorecard.json",
            "data/processed/p3_standard/0c9ece194f8f25e2/M04.joblib",
            "data/processed/development_freeze/a6e6aa62dc6eafd5/freeze_manifest.json",
            f"data/processed/oot_validation/{OOT_RUN}/manifest.json",
        )
    }
    atomic_json(
        OUTPUT / "scorecard_integrity.json",
        {
            "freeze_id": data["freeze"]["freeze_id"],
            "oot_run": data["oot"]["run_hash"],
            "periods": score_rows,
            "config": config,
            "source_artifact_sha256": sources,
            "versions": {**package_versions(), "scipy": scipy.__version__},
        },
    )
    pd.DataFrame(
        [
            {
                "period": row["period"],
                "population_rows": row["population_rows"],
                "checked_rows": row["checked_rows"],
                "skipped_rows": row["skipped_rows"],
                "chunk_size": row["chunk_size"],
                "elapsed_seconds": row["elapsed_seconds"],
                "sampled_peak_rss_bytes": row["sampled_peak_rss_bytes"],
                **{
                    f"{key}_{metric}": value
                    for key, stats in row["errors"].items()
                    for metric, value in stats.items()
                },
            }
            for row in score_rows
        ]
    ).to_csv(OUTPUT / "scorecard_integrity.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(
        OUTPUT / "calibration_diagnostics.csv", index=False
    )
    atomic_json(
        OUTPUT / "calibration_diagnostics.json",
        {
            "freeze_id": data["freeze"]["freeze_id"],
            "oot_run": data["oot"]["run_hash"],
            "clip_epsilon": eps,
            "rows": calibration_rows,
            "reliability": curves,
            "source_artifact_sha256": sources,
            "versions": {**package_versions(), "scipy": scipy.__version__},
        },
    )
    _plots(score_rows, calibration_rows, curves)
    (OUTPUT / "verification.md").write_text(
        _verification_markdown(
            data, score_rows, calibration_rows, profiles, config, eps
        ),
        encoding="utf-8",
    )
    print("Calibration rows", len(calibration_rows), "output", OUTPUT)


if __name__ == "__main__":
    main()
