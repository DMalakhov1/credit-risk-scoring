"""Read-only local explanations of frozen M04/M05/M07 on Train/Validation."""

from __future__ import annotations

import hashlib
import json
import os
import resource
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/task025_matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/task025_cache")

import joblib
import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from threadpoolctl import threadpool_limits

from credit_risk.compute import atomic_json, sha256_file
from credit_risk.development_freeze import CALIBRATION_RUNS
from credit_risk.explainability import (
    checked_additivity,
    explain_frozen,
    global_importance,
)
from credit_risk.provenance import verify_historical_v1
from credit_risk.report import STANDARD_RUNS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist/task025"
CONFIG = ROOT / "configs/task025_explainability.yaml"
MARTS = {
    "train": ROOT / "data/processed/feature_mart_train.parquet",
    "validation": ROOT / "data/processed/feature_mart_validation.parquet",
}
EXPECTED = {"train": (310689, 50, 71), "validation": (80614, 72, 80)}


def _sample(
    path: Path, names: list[str], count: int, seed: int, expected: tuple[int, int, int]
):
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != expected[0]:
        raise ValueError("Research mart row count differs")
    positions = np.sort(
        np.random.default_rng(seed).choice(expected[0], count, replace=False)
    )
    table = parquet.read(columns=["WEEK_NUM", "target", *names]).take(positions)
    frame = table.to_pandas()
    if frame.WEEK_NUM.isna().any() or not frame.WEEK_NUM.between(*expected[1:]).all():
        raise ValueError("Research mart time window differs")
    if not frame.target.isin([0, 1]).all():
        raise ValueError("Research mart target differs")
    return positions, frame


def _plots(
    directory: Path,
    names: list[str],
    values: np.ndarray,
    transformed: pd.DataFrame,
    importance: pd.DataFrame,
    top_n: int,
):
    ranking = importance.head(12).iloc[::-1]
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.barh(ranking.feature, ranking.mean_absolute_log_odds_contribution)
    axis.set_xlabel("Mean |contribution|, raw log-odds")
    fig.tight_layout()
    fig.savefig(directory / "global_importance.png", dpi=140)
    plt.close(fig)

    top = importance.feature.head(12).tolist()
    fig, axis = plt.subplots(figsize=(8, 5))
    for rank, name in enumerate(top):
        column = names.index(name)
        v = values[:, column]
        jitter = np.random.default_rng(42 + rank).uniform(-0.3, 0.3, size=len(v))
        feature = pd.to_numeric(transformed[name], errors="coerce").to_numpy()
        finite = np.isfinite(feature)
        if finite.any():
            low, high = np.nanpercentile(feature[finite], [5, 95])
            scaled = (
                np.clip((feature - low) / (high - low), 0, 1)
                if high > low
                else np.full(len(v), 0.5)
            )
            axis.scatter(
                v[finite],
                (rank + jitter)[finite],
                c=scaled[finite],
                cmap="coolwarm",
                vmin=0,
                vmax=1,
                s=6,
                alpha=0.45,
            )
        if (~finite).any():
            axis.scatter(
                v[~finite], (rank + jitter)[~finite], c="gray", s=6, alpha=0.45
            )
    axis.set_yticks(range(len(top)), top)
    axis.invert_yaxis()
    axis.set_xlabel("Contribution to raw log-odds")
    fig.colorbar(
        plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 1)),
        ax=axis,
        label="Within-feature value: low → high",
    )
    fig.tight_layout()
    fig.savefig(directory / "beeswarm.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, top_n, figsize=(5 * top_n, 4))
    for axis, name in zip(np.atleast_1d(axes), top[:top_n], strict=True):
        axis.scatter(transformed[name], values[:, names.index(name)], s=8, alpha=0.5)
        axis.set_title(name, fontsize=8)
        axis.set_xlabel("Model input")
        axis.set_ylabel("Raw log-odds contribution")
    fig.tight_layout()
    fig.savefig(directory / "dependence_top.png", dpi=140)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    order = np.argsort(np.abs(values[0]))[-12:]
    axis.barh(np.asarray(names)[order], values[0, order])
    axis.set_xlabel("One sampled Train case: raw log-odds contribution")
    fig.tight_layout()
    fig.savefig(directory / "individual.png", dpi=140)
    plt.close(fig)


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text())
    verified = verify_historical_v1(ROOT)
    if config["threads"] != 2 or not (
        0 < config["train_rows"] <= 256 and 0 < config["validation_rows"] <= 256
    ):
        raise ValueError("Resource-limited explanation configuration differs")
    manifest = json.loads((ROOT / STANDARD_RUNS["M05"] / "manifest.json").read_text())
    names = manifest["feature_names"]
    if len(names) != 23 or len(set(names)) != 23:
        raise ValueError("Frozen input schema differs")
    for period, path in MARTS.items():
        if sha256_file(path) != manifest["data_hashes"][f"{period}_mart"]:
            raise ValueError("Research mart SHA differs")
    freeze = json.loads(
        (
            ROOT
            / "data/processed/development_freeze/a6e6aa62dc6eafd5/freeze_manifest.json"
        ).read_text()
    )
    if freeze["freeze_id"] != "0960c3e8ab288cb9" or freeze["input_schema"] != names:
        raise ValueError("Frozen schema or freeze ID differs")
    OUT.mkdir(parents=True, exist_ok=True)
    samples = {
        period: _sample(
            path, names, config[f"{period}_rows"], config["seed"] + i, EXPECTED[period]
        )
        for i, (period, path) in enumerate(MARTS.items())
    }
    summary = {
        "config": config,
        "config_sha256": sha256_file(CONFIG),
        "script_sha256": sha256_file(Path(__file__)),
        "explainability_source_sha256": sha256_file(
            ROOT / "src/credit_risk/explainability.py"
        ),
        "freeze_id": freeze["freeze_id"],
        "historical_verification_mode": verified["mode"],
        "data_hashes": {k: sha256_file(v) for k, v in MARTS.items()},
        "models": {},
        "sample_positions_sha256": {
            period: hashlib.sha256(positions.tobytes()).hexdigest()
            for period, (positions, _) in samples.items()
        },
    }
    with threadpool_limits(limits=2):
        for model_id in ("M04", "M05", "M07"):
            start = time.monotonic()
            directory = ROOT / STANDARD_RUNS[model_id]
            metadata = json.loads((directory / f"{model_id}.json").read_text())
            model_path = directory / f"{model_id}.joblib"
            if sha256_file(model_path) != metadata["model_sha256"]:
                raise ValueError(f"{model_id} model SHA differs")
            output_names = metadata["output_feature_names"]
            if len(output_names) != metadata["output_feature_count"] or set(
                output_names
            ) != set(metadata["lineage"]):
                raise ValueError("Saved lineage or feature count differs")
            if any(
                info["source"] not in names for info in metadata["lineage"].values()
            ):
                raise ValueError("Saved lineage source differs")
            model = joblib.load(model_path)
            scorecard = None
            if model_id == "M04":
                scorecard = json.loads((directory / "M04.scorecard.json").read_text())
                if scorecard["model_sha256"] != metadata["model_sha256"]:
                    raise ValueError("Frozen scorecard model SHA differs")
            bundle_dir = (
                ROOT
                / "data/processed/calibration_standard"
                / CALIBRATION_RUNS[model_id]
            )
            bundle_path = bundle_dir / f"{model_id}.bundle.joblib"
            frozen_bundle_sha = freeze["models_and_calibrators"][model_id][
                "bundle_sha256"
            ]
            if sha256_file(bundle_path) != frozen_bundle_sha:
                raise ValueError("Frozen calibration bundle SHA differs")
            bundle = joblib.load(bundle_path)
            if (
                bundle.method
                != json.loads((bundle_dir / f"{model_id}.json").read_text())[
                    "chosen_method"
                ]
            ):
                raise ValueError("Frozen calibration method differs")
            all_values, all_transformed, all_baselines = [], [], []
            checks, individuals = {}, {}
            for period, (positions, frame) in samples.items():
                x = frame[names]
                values, baseline, margin, transformed = explain_frozen(
                    model_id, model, x, output_names
                )
                raw_pd = model.predict_proba(x)[:, 1]
                tolerance = "linear_" if model_id == "M04" else ""
                checks[period] = checked_additivity(
                    values,
                    baseline,
                    margin,
                    raw_pd,
                    margin_tolerance=config[f"{tolerance}margin_abs_tolerance"],
                    pd_tolerance=config[
                        "linear_pd_abs_tolerance"
                        if model_id == "M04"
                        else "raw_pd_abs_tolerance"
                    ],
                )
                if scorecard is not None:
                    factor = float(scorecard["factor"])
                    offset = float(scorecard["offset"])
                    score_error = np.max(
                        np.abs(
                            (offset - factor * baseline - factor * values.sum(axis=1))
                            - (offset - factor * margin)
                        )
                    )
                    if score_error > 1e-10:
                        raise ValueError("M04 raw score additivity differs")
                    checks[period]["raw_score_max_abs_error"] = float(score_error)
                pred_path = directory / f"{model_id}.{period}_predictions.parquet"
                if sha256_file(pred_path) != metadata["prediction_sha256"][period]:
                    raise ValueError("Frozen prediction SHA differs")
                saved = (
                    pq.read_table(
                        pred_path,
                        columns=["row_index", "WEEK_NUM", "target", "probability_bad"],
                    )
                    .take(positions)
                    .to_pandas()
                )
                if (
                    not np.array_equal(saved.row_index.to_numpy(), positions)
                    or not np.array_equal(
                        saved.WEEK_NUM.to_numpy(), frame.WEEK_NUM.to_numpy()
                    )
                    or not np.array_equal(
                        saved.target.to_numpy(), frame.target.to_numpy()
                    )
                ):
                    raise ValueError("Frozen prediction rows differ")
                prediction_error = float(
                    np.max(np.abs(saved.probability_bad.to_numpy() - raw_pd))
                )
                if (
                    prediction_error
                    > config[
                        "linear_pd_abs_tolerance"
                        if model_id == "M04"
                        else "raw_pd_abs_tolerance"
                    ]
                ):
                    raise ValueError("Frozen raw prediction differs")
                checks[period]["saved_raw_pd_max_abs_error"] = prediction_error
                calibrated = bundle.predict_proba(x.iloc[:1])[:, 1]
                individuals[period] = {
                    "sample_row_index": int(positions[0]),
                    "baseline_raw_log_odds": float(baseline[0]),
                    "sum_contribution_raw_log_odds": float(values[0].sum()),
                    "raw_model_output_log_odds": float(margin[0]),
                    "raw_pd": float(raw_pd[0]),
                    "calibrated_pd": float(calibrated[0]),
                    "calibration_method": bundle.method,
                    "contributions_raw_log_odds": dict(
                        zip(output_names, values[0].tolist(), strict=True)
                    ),
                }
                if scorecard is not None:
                    factor = float(scorecard["factor"])
                    offset = float(scorecard["offset"])
                    individuals[period].update(
                        raw_score=float(offset - factor * margin[0]),
                        base_score=float(offset - factor * baseline[0]),
                        score_contributions={
                            name: float(-factor * value)
                            for name, value in zip(output_names, values[0], strict=True)
                        },
                    )
                all_values.append(values)
                all_transformed.append(transformed)
                all_baselines.append(baseline)
            values = np.vstack(all_values)
            baselines = np.concatenate(all_baselines)
            baseline_spread = float(np.ptp(baselines))
            if (
                baseline_spread
                > config[
                    "linear_margin_abs_tolerance"
                    if model_id == "M04"
                    else "margin_abs_tolerance"
                ]
            ):
                raise ValueError("Model baseline differs across selected rows")
            transformed = pd.concat(all_transformed, ignore_index=True)
            model_out = OUT / model_id
            model_out.mkdir(parents=True, exist_ok=True)
            importance = global_importance(values, output_names)
            importance.to_csv(model_out / "global_importance.csv", index=False)
            np.savez_compressed(
                model_out / "additive_values.npz",
                contributions=values,
                baseline=baselines,
                feature_names=np.asarray(output_names),
            )
            _plots(
                model_out,
                output_names,
                values,
                transformed,
                importance,
                config["top_dependence_features"],
            )
            atomic_json(model_out / "individual_explanations.json", individuals)
            output_hashes = {
                path.name: sha256_file(path)
                for path in model_out.iterdir()
                if path.is_file()
            }
            summary["models"][model_id] = {
                "model_sha256": metadata["model_sha256"],
                "bundle_sha256": frozen_bundle_sha,
                "feature_names": output_names,
                "lineage": metadata["lineage"],
                "checks": checks,
                "sample_counts": {p: len(s[0]) for p, s in samples.items()},
                "top_five": importance.head(5).to_dict("records"),
                "explanation_seconds": round(time.monotonic() - start, 3),
                "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / 1024**3,
                "output_scale": (
                    "raw model log-odds; expit yields raw PD; "
                    "calibrated PD is a separate non-additive map"
                ),
                "output_sha256": output_hashes,
                "baseline_raw_log_odds": float(baselines[0]),
                "baseline_spread": baseline_spread,
            }
            del model, bundle
    atomic_json(OUT / "manifest.json", summary)
    (OUT / "README.md").write_text(
        "# TASK-025 — local research explanations\n\n"
        "Native TreeSHAP (M05/M07) and exact linear contributions (M04) are "
        "on the raw model log-odds scale. Baseline plus contributions gives "
        "the raw margin; sigmoid gives raw PD. M04 raw score is the saved "
        "scorecard's affine transform of this margin. Calibrated PD is a "
        "separate non-additive post-processing output.\n\n"
        "The 128 Train and 128 Validation rows per model were selected with "
        "fixed seed 42/43 from SHA-verified marts; no OOT rows were used. "
        "These local plots and individual explanations contain derived "
        "credit data and must not be published. SHAP is an association-based "
        "model explanation, not a causal effect. Correlated features can "
        "share attribution differently.\n\n"
        "See manifest.json for input/output hashes, lineage, tolerances, "
        "additivity, prediction agreement and resource measurements.\n",
        encoding="utf-8",
    )
    print(json.dumps({m: s["checks"] for m, s in summary["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
