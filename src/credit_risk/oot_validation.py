"""Independent research OOT evaluation of the pre-frozen model bundles."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

from .baselines import binary_smoke_metrics
from .calibration import MODEL_PATHS, calibration_line, clipped, reliability
from .compute import (
    atomic_json,
    package_versions,
    sampled_peak_rss,
    sha256_file,
    stable_hash,
)
from .credit_policy import evaluate_policy, policy_frontier
from .development_freeze import CALIBRATION_RUNS, freeze_digest
from .development_validation import cap_deciles, paired_bootstrap_gini
from .mart_validation import prepare_research_inputs
from .monitoring import drift, weekly_backtest
from .scorecard import score_samples, score_scale
from .temporal_marts import research_predictors

FREEZE_RUN = "a6e6aa62dc6eafd5"
FREEZE_ID = "0960c3e8ab288cb9"
SOURCE_PATHS = (
    "src/credit_risk/oot_validation.py",
    "src/credit_risk/temporal_marts.py",
    "scripts/run_oot_validation.py",
    "scripts/prepare_oot_mart.py",
)


def apply_frozen_policy(
    y,
    pd_bad,
    *,
    cutoff: float | None,
    lgd: float,
    margin: float,
    costs: float,
    appetite: float,
) -> dict:
    """Apply a development-chosen whole-tie cutoff; never optimize on OOT."""
    labels = np.asarray(y, dtype=int)
    probability = np.asarray(pd_bad, dtype=float)
    if cutoff is not None and not 0 <= cutoff <= 1:
        raise ValueError("Frozen cutoff outside [0, 1]")
    frontier = policy_frontier(labels, probability)
    approved = int((probability <= cutoff).sum()) if cutoff is not None else 0
    result = evaluate_policy(
        frontier, approved, lgd=lgd, margin=margin, costs=costs, total=len(labels)
    )
    result["cutoff"] = cutoff
    result.update(
        {
            "risk_appetite_expected_br": appetite,
            "risk_appetite_met": result["expected_approved_br"] is not None
            and result["expected_approved_br"] <= appetite,
            "lgd": lgd,
            "margin": margin,
            "costs": costs,
            "ead": 1.0,
        }
    )
    return result


def pareto_comparison(
    axes: dict[str, dict[str, float]], directions: dict[str, str]
) -> dict:
    """Exact weak/strict Pareto comparison on the frozen separate axes."""
    if not axes or any(set(values) != set(directions) for values in axes.values()):
        raise ValueError("Pareto axes differ from frozen directions")
    if any(direction not in ("higher", "lower") for direction in directions.values()):
        raise ValueError("Unknown Pareto direction")
    dominates = {model: [] for model in axes}
    for candidate, values in axes.items():
        for challenger, other in axes.items():
            if candidate == challenger:
                continue
            weak = all(
                values[key] >= other[key]
                if direction == "higher"
                else values[key] <= other[key]
                for key, direction in directions.items()
            )
            strict = any(
                values[key] > other[key]
                if direction == "higher"
                else values[key] < other[key]
                for key, direction in directions.items()
            )
            if weak and strict:
                dominates[candidate].append(challenger)
    dominated = {model for targets in dominates.values() for model in targets}
    return {
        "dominates": dominates,
        "pareto_front": sorted(set(axes) - dominated),
        "automatic_champion": None,
    }


def verify_frozen_inputs(root: Path) -> dict:
    """Read-only preflight; fail before any OOT read if frozen provenance differs."""
    directory = root / "data/processed/development_freeze" / FREEZE_RUN
    frozen = json.loads((directory / "freeze_manifest.json").read_text())
    if frozen.get("freeze_id") != FREEZE_ID or freeze_digest(frozen) != FREEZE_ID:
        raise ValueError("Pre-OOT freeze ID differs")
    paths = {
        "config": "configs/development_freeze.yaml",
        "whitelist": "configs/research_features.yaml",
        "special_config": "configs/baseline_p2.yaml",
        **{
            f"{name}_mart": f"data/processed/feature_mart_{name}.parquet"
            for name in ("train", "validation", "calibration")
        },
    }
    if any(
        sha256_file(root / path) != frozen["input_sha256"][key]
        for key, path in paths.items()
    ):
        raise ValueError("Pre-OOT data or config hash differs")
    if any(
        sha256_file(root / path.removeprefix("source:")) != digest
        for path, digest in frozen["input_sha256"].items()
        if path.startswith("source:")
    ):
        raise ValueError("Pre-OOT source hash differs")
    if any(
        sha256_file(directory / name) != digest
        for name, digest in frozen["artifact_sha256"].items()
    ):
        raise ValueError("Pre-OOT artifact hash differs")
    if (
        frozen["reference_bins_sha256"]
        != frozen["artifact_sha256"]["monitoring_reference.json"]
        or frozen["scenario_policy_sha256"]
        != frozen["artifact_sha256"]["policy_scenarios.json"]
    ):
        raise ValueError("Frozen reference or policy table differs")
    names = research_predictors(root)
    if names != frozen["input_schema"]:
        raise ValueError("Frozen input schema differs")
    for model, identity in frozen["models_and_calibrators"].items():
        base_directory = root / MODEL_PATHS[model]
        base = base_directory / f"{model}.joblib"
        calibration = (
            root / "data/processed/calibration_standard" / CALIBRATION_RUNS[model]
        )
        base_manifest = json.loads((base_directory / "manifest.json").read_text())
        calibration_manifest = json.loads((calibration / "manifest.json").read_text())
        if (
            sha256_file(base) != identity["base_sha256"]
            or sha256_file(
                calibration / f"{model}.{identity['calibrator_method']}.joblib"
            )
            != identity["calibrator_sha256"]
            or sha256_file(calibration / f"{model}.bundle.joblib")
            != identity["bundle_sha256"]
            or sha256_file(calibration / f"{model}.predictions.parquet")
            != identity["predictions_sha256"]
            or calibration_manifest["run_hash"] != identity["calibration_run_hash"]
            or calibration_manifest["base"]["sha256"] != identity["base_sha256"]
            or calibration_manifest["base"]["run_hash"] != base_manifest["run_hash"]
            or sha256_file(root / "configs/calibration_standard.yaml")
            != calibration_manifest["input_sha256"]["config"]
            or any(
                sha256_file(root / name) != digest
                for name, digest in base_manifest["source_hashes"].items()
                if name.startswith("configs/")
            )
        ):
            raise ValueError(f"Frozen model or calibrator differs: {model}")
    rules = frozen["oot_comparison_rules"]
    if (
        rules.get("frozen_candidates") != ["M04", "M05", "M07"]
        or set(frozen["models_and_calibrators"]) != set(rules["frozen_candidates"])
        or rules.get("comparison_rule")
        != "report_each_axis_separately_and_pareto_dominance_no_weighted_sum"
        or rules.get("champion_rule")
        != "no_automatic_single_winner_report_tradeoffs_and_interpretability"
        or rules.get("pareto_directions")
        != {
            "gini": "higher",
            "log_loss": "lower",
            "absolute_oe_error": "lower",
            "pd_psi": "lower",
            "expected_profit": "higher",
        }
        or not rules.get("apply_same_rows_and_frozen_base_scenario_cutoffs")
        or not rules.get("no_post_oot_model_calibrator_policy_or_cutoff_changes")
    ):
        raise ValueError("Frozen Champion/Challenger rules are incomplete")
    scenarios = json.loads((directory / "policy_scenarios.json").read_text())
    if (
        len(scenarios["scenarios"]) != 81
        or {model: row["cutoff"] for model, row in scenarios["base_policies"].items()}
        != frozen["base_scenario_cutoffs"]
    ):
        raise ValueError("Frozen scenario policies differ")
    return frozen


def _checkpoint(directory: Path, model: str, run_hash: str) -> dict | None:
    path = directory / f"{model}.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    prediction = directory / f"{model}.predictions.parquet"
    if (
        result.get("complete") is not True
        or result.get("run_hash") != run_hash
        or result.get("prediction_sha256") != sha256_file(prediction)
    ):
        raise ValueError(f"OOT checkpoint differs: {model}")
    return result


def _score_model(
    root: Path,
    directory: Path,
    run_hash: str,
    model: str,
    x: pd.DataFrame,
    y: np.ndarray,
    metadata: pd.DataFrame,
    reference: dict,
    frozen: dict,
) -> dict:
    calibration = root / "data/processed/calibration_standard" / CALIBRATION_RUNS[model]
    calibration_manifest = json.loads((calibration / "manifest.json").read_text())
    reliability_edges = calibration_manifest["config"]["reliability_bin_edges"]
    identity = frozen["models_and_calibrators"][model]
    with sampled_peak_rss() as memory:
        start = time.perf_counter()
        bundle = joblib.load(calibration / f"{model}.bundle.joblib")
        with threadpool_limits(limits=2):
            raw = clipped(bundle.base_model.predict_proba(x)[:, 1], bundle.eps)
            calibrated = bundle.predict_proba(x)[:, 1]
        predict_seconds = time.perf_counter() - start
    if (
        bundle.method != identity["calibrator_method"]
        or bundle.feature_names != x.columns.tolist()
    ):
        raise ValueError(f"Frozen bundle method or feature order differs: {model}")
    if len(raw) != len(y) or len(calibrated) != len(y):
        raise ValueError("OOT predictions do not match rows")
    prediction = metadata[["case_id", "WEEK_NUM"]].copy()
    prediction["target"] = y
    prediction["raw_pd"] = raw
    prediction["calibrated_pd"] = calibrated
    if model == "M04":
        factor, offset = score_scale()
        prediction["raw_score"] = score_samples(
            bundle.base_model, x, factor=factor, offset=offset
        )
    prediction_path = directory / f"{model}.predictions.parquet"
    prediction.to_parquet(prediction_path, index=False)
    result = {
        "complete": True,
        "model": model,
        "run_hash": run_hash,
        "freeze_id": FREEZE_ID,
        "model_and_calibrator": identity,
        "rows": len(y),
        "bad": int(y.sum()),
        "raw_metrics": binary_smoke_metrics(y, raw),
        "calibrated_metrics": binary_smoke_metrics(y, calibrated),
        "raw_calibration_line": calibration_line(y, raw, bundle.eps),
        "calibrated_calibration_line": calibration_line(y, calibrated, bundle.eps),
        "raw_reliability": reliability(y, raw, reliability_edges),
        "calibrated_reliability": reliability(y, calibrated, reliability_edges),
        "cap_deciles": cap_deciles(y, calibrated),
        "weekly": [
            {
                "week": int(week),
                **weekly_backtest(
                    y[metadata.WEEK_NUM.to_numpy() == week],
                    calibrated[metadata.WEEK_NUM.to_numpy() == week],
                ),
            }
            for week in sorted(metadata.WEEK_NUM.unique())
        ],
        "pd_psi_oot_vs_train": drift(
            reference["pd"][model]["calibrated"],
            calibrated,
            smoothing=frozen["config"]["monitoring"]["psi_count_smoothing"],
            amber=frozen["config"]["monitoring"]["green_amber"],
            red=frozen["config"]["monitoring"]["amber_red"],
        ),
        "predict_seconds_including_bundle_load": predict_seconds,
        "peak_rss_bytes_sampled": memory["peak_bytes"],
        "prediction_sha256": sha256_file(prediction_path),
        "prediction_bytes": prediction_path.stat().st_size,
    }
    atomic_json(directory / f"{model}.json", result)
    return result


def run_oot_validation(root: Path) -> dict:
    root = root.resolve()
    frozen = verify_frozen_inputs(root)
    available = psutil.virtual_memory().available
    if available < 4 * 2**30:
        raise RuntimeError(f"Available RAM below 4 GiB: {available / 2**30:.3f} GiB")
    mart_path = root / "data/processed/feature_mart_oot.parquet"
    mart_metadata = json.loads(
        (root / "data/processed/oot_mart_metadata.json").read_text()
    )
    if (
        mart_metadata["mart_sha256"] != sha256_file(mart_path)
        or mart_metadata["rows"] != 85893
        or mart_metadata["weeks"] != [86, 91]
        or mart_metadata["overlap_with_development"] != 0
    ):
        raise ValueError("OOT mart identity differs")
    source_hashes = {name: sha256_file(root / name) for name in SOURCE_PATHS}
    identity = {
        "freeze_id": FREEZE_ID,
        "oot_mart_sha256": mart_metadata["mart_sha256"],
        "oot_mart_metadata_sha256": sha256_file(
            root / "data/processed/oot_mart_metadata.json"
        ),
        "source_sha256": source_hashes,
    }
    run_hash = stable_hash(identity)[:16]
    directory = root / "data/processed/oot_validation" / run_hash
    final_path = directory / "manifest.json"
    if final_path.exists():
        final = json.loads(final_path.read_text())
        if final["run_hash"] != run_hash or any(
            sha256_file(directory / name) != digest
            for name, digest in final["artifact_sha256"].items()
        ):
            raise ValueError("Saved OOT run differs")
        return final
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(
        directory / "run_identity.json",
        {**identity, "run_hash": run_hash, "versions": package_versions()},
    )
    names = frozen["input_schema"]
    mart = pd.read_parquet(mart_path)
    x, y_series, metadata = prepare_research_inputs(
        mart,
        names,
        pd.read_csv(root / "data/processed/04_feature_registry.csv"),
        pd.read_csv(root / "data/processed/04_derived_feature_spec.csv"),
        first_week=86,
        last_week=91,
        expected_rows=85893,
    )
    y = y_series.to_numpy()
    reference = json.loads(
        (
            root
            / "data/processed/development_freeze"
            / FREEZE_RUN
            / "monitoring_reference.json"
        ).read_text()
    )
    models = {}
    for model in frozen["oot_comparison_rules"]["frozen_candidates"]:
        models[model] = _checkpoint(directory, model, run_hash)
        if models[model] is None:
            models[model] = _score_model(
                root, directory, run_hash, model, x, y, metadata, reference, frozen
            )
    probabilities = {}
    for model in models:
        saved = pd.read_parquet(directory / f"{model}.predictions.parquet")
        if (
            not np.array_equal(saved.case_id, metadata.case_id)
            or not np.array_equal(saved.target, y)
            or not np.array_equal(saved.WEEK_NUM, metadata.WEEK_NUM)
        ):
            raise ValueError(f"Saved OOT row alignment differs: {model}")
        probabilities[model] = saved.calibrated_pd.to_numpy()
    bootstrap = paired_bootstrap_gini(y, probabilities, repeats=1000, seed=42)
    monitor_config = frozen["config"]["monitoring"]
    monitoring = {"pd": [], "factors": [], "backtesting": []}
    for week in sorted(metadata.WEEK_NUM.unique()):
        week_mask = metadata.WEEK_NUM.to_numpy() == week
        for model, p in probabilities.items():
            report = drift(
                reference["pd"][model]["calibrated"],
                p[week_mask],
                smoothing=monitor_config["psi_count_smoothing"],
                amber=monitor_config["green_amber"],
                red=monitor_config["amber_red"],
            )
            monitoring["pd"].append(
                {
                    "model": model,
                    "week": int(week),
                    "psi": report["value"],
                    "status": report["status"],
                    "counts": report["counts"],
                    "mean_pd": float(p[week_mask].mean()),
                }
            )
            monitoring["backtesting"].append(
                {
                    "model": model,
                    "week": int(week),
                    **weekly_backtest(y[week_mask], p[week_mask]),
                }
            )
        for name in names:
            report = drift(
                reference["factors"][name],
                x.loc[week_mask, name],
                smoothing=monitor_config["psi_count_smoothing"],
                amber=monitor_config["green_amber"],
                red=monitor_config["amber_red"],
            )
            monitoring["factors"].append(
                {
                    "feature": name,
                    "week": int(week),
                    "csi": report["value"],
                    "status": report["status"],
                    "missing_rate": report["missing_rate"],
                    "counts": report["counts"],
                }
            )
    policies_frozen = json.loads(
        (
            root
            / "data/processed/development_freeze"
            / FREEZE_RUN
            / "policy_scenarios.json"
        ).read_text()
    )
    policies = []
    for row in policies_frozen["scenarios"]:
        model = row["model"]
        result = apply_frozen_policy(
            y,
            probabilities[model],
            cutoff=row["cutoff"],
            lgd=row["lgd"],
            margin=row["margin"],
            costs=row["costs"],
            appetite=row["risk_appetite_expected_br"],
        )
        policies.append({"model": model, **result})
    base = frozen["config"]["policy"]["base"]
    base_policies = {
        model: next(
            row
            for row in policies
            if row["model"] == model
            and all(row[key] == value for key, value in base.items())
        )
        for model in models
    }
    axes = {
        model: {
            "gini": result["calibrated_metrics"]["gini"],
            "log_loss": result["calibrated_metrics"]["log_loss"],
            "absolute_oe_error": abs(
                result["calibrated_metrics"]["observed_over_expected"] - 1
            ),
            "pd_psi": result["pd_psi_oot_vs_train"]["value"],
            "expected_profit": base_policies[model]["expected_profit"],
        }
        for model, result in models.items()
    }
    comparison = {
        "axes": axes,
        **pareto_comparison(axes, frozen["oot_comparison_rules"]["pareto_directions"]),
        "interpretability": frozen["oot_comparison_rules"]["report_interpretability"],
        "comparison_rule": frozen["oot_comparison_rules"]["comparison_rule"],
        "champion_rule": frozen["oot_comparison_rules"]["champion_rule"],
        "same_oot_rows": True,
        "frozen_base_cutoffs": frozen["base_scenario_cutoffs"],
    }
    outputs = {
        "bootstrap_gini.json": {
            "pairs": bootstrap,
            "conditional_on_fixed_predictions": True,
            "does_not_fully_capture_temporal_dependence_or_model_selection": True,
        },
        "monitoring.json": {
            **monitoring,
            "immediate_fields": ["pd", "factors"],
            "target_dependent_field": "backtesting",
            "retrospective_only": True,
        },
        "policies.json": {
            "scenarios": policies,
            "base_policies": base_policies,
            "unit_ead_scenario_not_money": True,
            "conditional_on_labeled_population": True,
        },
        "champion_challenger.json": comparison,
    }
    artifact_hashes = {
        f"{model}.json": sha256_file(directory / f"{model}.json") for model in models
    }
    artifact_hashes.update(
        {
            f"{model}.predictions.parquet": models[model]["prediction_sha256"]
            for model in models
        }
    )
    for name, payload in outputs.items():
        atomic_json(directory / name, payload)
        artifact_hashes[name] = sha256_file(directory / name)
    final = {
        **identity,
        "run_hash": run_hash,
        "freeze_manifest_sha256": sha256_file(
            root
            / "data/processed/development_freeze"
            / FREEZE_RUN
            / "freeze_manifest.json"
        ),
        "rows": len(y),
        "bad": int(y.sum()),
        "good": int(len(y) - y.sum()),
        "weeks": [86, 91],
        "artifact_sha256": artifact_hashes,
        "complete": True,
    }
    atomic_json(final_path, final)
    return final
