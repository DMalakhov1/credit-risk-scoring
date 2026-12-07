"""Read frozen development artifacts and create the pre-OOT research freeze."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import yaml
from scipy.special import logit

from .baselines import binary_smoke_metrics
from .calibration import MODEL_PATHS, clipped
from .compute import atomic_json, package_versions, sha256_file, stable_hash
from .credit_policy import (
    choose_policy,
    common_attainable_counts,
    evaluate_policy,
    fractional_volume_diagnostic,
    policy_frontier,
)
from .development_validation import cap_deciles, paired_bootstrap_gini
from .monitoring import drift, train_reference, weekly_backtest
from .temporal_marts import research_predictors

CALIBRATION_RUNS = {
    "M04": "42f1d4e6d06f8404",
    "M05": "ce39ee65345d4ab2",
    "M07": "35ed258b24770729",
}
SOURCE_PATHS = (
    "src/credit_risk/credit_policy.py",
    "src/credit_risk/development_validation.py",
    "src/credit_risk/monitoring.py",
    "src/credit_risk/development_freeze.py",
    "scripts/run_development_freeze.py",
)


def freeze_digest(payload: dict) -> str:
    return stable_hash(
        {key: value for key, value in payload.items() if key != "freeze_id"}
    )[:16]


def _read_model(root: Path, model: str) -> dict:
    calibration_dir = (
        root / "data/processed/calibration_standard" / CALIBRATION_RUNS[model]
    )
    result_path = calibration_dir / f"{model}.json"
    result = json.loads(result_path.read_text())
    manifest = json.loads((calibration_dir / "manifest.json").read_text())
    if (
        not result["complete"]
        or result["run_hash"] != manifest["run_hash"]
        or result["chosen_method"] not in ("platt", "isotonic")
        or manifest["result_sha256"] != sha256_file(result_path)
        or any(
            sha256_file(calibration_dir / name) != digest
            for name, digest in result["artifact_sha256"].items()
        )
    ):
        raise ValueError(f"Calibration checkpoint differs: {model}")
    base_dir = root / MODEL_PATHS[model]
    base_result = json.loads((base_dir / f"{model}.json").read_text())
    if (
        result["base"]["sha256"] != base_result["model_sha256"]
        or sha256_file(base_dir / f"{model}.joblib") != base_result["model_sha256"]
    ):
        raise ValueError(f"Frozen base model hash differs: {model}")
    predictions = {}
    for split in ("train", "validation"):
        path = base_dir / f"{model}.{split}_predictions.parquet"
        if sha256_file(path) != base_result["prediction_sha256"][split]:
            raise ValueError(f"Historical {split} predictions differ: {model}")
        predictions[split] = pd.read_parquet(path)
    development = pd.read_parquet(calibration_dir / f"{model}.predictions.parquet")
    return {
        "calibration_result": result,
        "calibration_manifest": manifest,
        "train": predictions["train"],
        "validation": predictions["validation"],
        "development": development,
        "calibrator_path": calibration_dir
        / f"{model}.{result['chosen_method']}.joblib",
        "base_prediction_hashes": base_result["prediction_sha256"],
    }


def _calibrate_saved(raw, method: str, calibrator, eps: float) -> np.ndarray:
    probability = clipped(raw, eps)
    if method == "platt":
        result = calibrator.predict_proba(logit(probability).reshape(-1, 1))[:, 1]
    elif method == "isotonic":
        result = calibrator.predict(probability)
    else:
        raise ValueError("Frozen calibration method differs")
    return clipped(result, eps)


def _save_json(directory: Path, name: str, payload, hashes: dict) -> None:
    path = directory / name
    atomic_json(path, payload)
    hashes[name] = sha256_file(path)


def run_development_freeze(root: Path) -> dict:
    root = root.resolve()
    available = psutil.virtual_memory().available
    if available < 4 * 2**30:
        raise RuntimeError(f"Available RAM below 4 GiB: {available / 2**30:.3f} GiB")
    config_path = root / "configs/development_freeze.yaml"
    config = yaml.safe_load(config_path.read_text())
    if (
        config["development_weeks"] != [84, 85]
        or config["bootstrap_repeats"] != 1000
        or config["seed"] != 42
    ):
        raise ValueError("Frozen development boundaries or bootstrap settings differ")
    names = research_predictors(root)
    models = {name: _read_model(root, name) for name in CALIBRATION_RUNS}
    data_root = root / "data/processed"
    mart_paths = {
        split: data_root / f"feature_mart_{split}.parquet"
        for split in ("train", "validation", "calibration")
    }
    input_hashes = {
        "config": sha256_file(config_path),
        "whitelist": sha256_file(root / "configs/research_features.yaml"),
        "special_config": sha256_file(
            root / config["monitoring"]["special_minus_one_from"]
        ),
        **{f"{split}_mart": sha256_file(path) for split, path in mart_paths.items()},
        **{f"source:{path}": sha256_file(root / path) for path in SOURCE_PATHS},
    }
    bundle_identity = {
        model: {
            "base_sha256": info["calibration_result"]["base"]["sha256"],
            "calibration_run_hash": info["calibration_result"]["run_hash"],
            "calibrator_method": info["calibration_result"]["chosen_method"],
            "calibrator_sha256": info["calibration_result"]["artifact_sha256"][
                info["calibrator_path"].name
            ],
            "bundle_sha256": info["calibration_result"]["artifact_sha256"][
                f"{model}.bundle.joblib"
            ],
            "predictions_sha256": info["calibration_result"]["artifact_sha256"][
                f"{model}.predictions.parquet"
            ],
        }
        for model, info in models.items()
    }
    identity = {
        "input_sha256": input_hashes,
        "bundles": bundle_identity,
        "feature_names": names,
        "config": config,
    }
    run_hash = stable_hash(identity)[:16]
    output = data_root / "development_freeze" / run_hash
    freeze_path = output / "freeze_manifest.json"
    if freeze_path.exists():
        frozen = json.loads(freeze_path.read_text())
        if frozen["run_hash"] != run_hash or frozen["freeze_id"] != freeze_digest(
            frozen
        ):
            raise ValueError("Existing freeze identity differs")
        if any(
            sha256_file(output / name) != digest
            for name, digest in frozen["artifact_sha256"].items()
        ):
            raise ValueError("Existing freeze artifact hash differs")
        return frozen
    output.mkdir(parents=True, exist_ok=True)
    marts = {
        split: pd.read_parquet(path, columns=["case_id", "WEEK_NUM", "target", *names])
        for split, path in mart_paths.items()
    }
    for split, expected, first, last in (
        ("train", 310689, 50, 71),
        ("validation", 80614, 72, 80),
        ("calibration", 45400, 81, 85),
    ):
        mart = marts[split]
        if (
            len(mart) != expected
            or not mart.case_id.is_unique
            or not mart.WEEK_NUM.between(first, last).all()
            or not mart.target.isin([0, 1]).all()
        ):
            raise ValueError(f"Saved {split} mart differs from approved split")
    for model, info in models.items():
        for split in ("train", "validation"):
            pred = info[split]
            mart = marts[split]
            if (
                len(pred) != len(mart)
                or not np.array_equal(pred.row_index, np.arange(len(mart)))
                or not np.array_equal(pred.target, mart.target)
                or not np.array_equal(pred.WEEK_NUM, mart.WEEK_NUM)
            ):
                raise ValueError(f"{model} {split} prediction rows differ")
        dev = info["development"]
        cal = marts["calibration"]
        if (
            len(dev) != len(cal)
            or not np.array_equal(dev.case_id, cal.case_id)
            or not np.array_equal(dev.target, cal.target)
            or not np.array_equal(dev.WEEK_NUM, cal.WEEK_NUM)
        ):
            raise ValueError(f"{model} Calibration prediction rows differ")
    mask = marts["calibration"].WEEK_NUM.isin(config["development_weeks"]).to_numpy()
    y = marts["calibration"].target.to_numpy()[mask]
    if int(mask.sum()) != 25940 or int(y.sum()) != 524:
        raise ValueError("Development partition differs from TASK-013 checkpoint")
    selected = {
        model: info["development"].selected_pd.to_numpy()[mask]
        for model, info in models.items()
    }
    monitoring_config = config["monitoring"]
    special_names = set(
        yaml.safe_load(
            (root / monitoring_config["special_minus_one_from"]).read_text()
        )["minus_one_special"]
    )
    reference = {
        "factors": {
            name: train_reference(
                marts["train"][name],
                quantiles=monitoring_config["numeric_quantiles"],
                special_value=-1 if name in special_names else None,
            )
            for name in names
        },
        "pd": {},
    }
    raw_validation = {}
    development = {}
    immediate = []
    backtesting = []
    for model, info in models.items():
        result = info["calibration_result"]
        eps = float(info["calibration_manifest"]["config"]["probability_clip_eps"])
        calibrator = joblib.load(info["calibrator_path"])
        train_raw = info["train"].probability_bad.to_numpy()
        train_selected = _calibrate_saved(
            train_raw, result["chosen_method"], calibrator, eps
        )
        reference["pd"][model] = {
            "raw": train_reference(
                train_raw, quantiles=monitoring_config["numeric_quantiles"]
            ),
            "calibrated": train_reference(
                train_selected, quantiles=monitoring_config["numeric_quantiles"]
            ),
        }
        val = info["validation"]
        val_pd = val.probability_bad.to_numpy()
        raw_validation[model] = {
            "metrics": binary_smoke_metrics(val.target, val_pd),
            "weekly": [
                {
                    "week": int(week),
                    **weekly_backtest(part.target, part.probability_bad),
                }
                for week, part in val.groupby("WEEK_NUM")
            ],
        }
        development[model] = {
            "metrics": binary_smoke_metrics(y, selected[model]),
            **cap_deciles(y, selected[model]),
        }
        for split, period, pd_values, pd_reference in (
            ("validation", "raw_validation", val_pd, reference["pd"][model]["raw"]),
            (
                "calibration",
                "calibrated_calibration",
                info["development"].selected_pd.to_numpy(),
                reference["pd"][model]["calibrated"],
            ),
        ):
            mart = marts[split]
            for week in sorted(mart.WEEK_NUM.unique()):
                week_mask = mart.WEEK_NUM.to_numpy() == week
                d = drift(
                    pd_reference,
                    pd_values[week_mask],
                    smoothing=monitoring_config["psi_count_smoothing"],
                    amber=monitoring_config["green_amber"],
                    red=monitoring_config["amber_red"],
                )
                immediate.append(
                    {
                        "model": model,
                        "period": period,
                        "week": int(week),
                        "pd_psi": d["value"],
                        "pd_psi_status": d["status"],
                        "mean_pd": float(pd_values[week_mask].mean()),
                    }
                )
                backtesting.append(
                    {
                        "model": model,
                        "period": period,
                        "week": int(week),
                        "calibration_fit_period": bool(
                            period == "calibrated_calibration" and week <= 83
                        ),
                        **weekly_backtest(
                            mart.target.to_numpy()[week_mask], pd_values[week_mask]
                        ),
                    }
                )
    factor_drift = []
    for split in ("validation", "calibration"):
        mart = marts[split]
        for week in sorted(mart.WEEK_NUM.unique()):
            part = mart.loc[mart.WEEK_NUM == week]
            for name in names:
                d = drift(
                    reference["factors"][name],
                    part[name],
                    smoothing=monitoring_config["psi_count_smoothing"],
                    amber=monitoring_config["green_amber"],
                    red=monitoring_config["amber_red"],
                )
                factor_drift.append(
                    {
                        "period": split,
                        "week": int(week),
                        "feature": name,
                        "csi": d["value"],
                        "status": d["status"],
                        "missing_rate": d["missing_rate"],
                        "counts": d["counts"],
                    }
                )
    bootstrap = paired_bootstrap_gini(
        y,
        selected,
        repeats=config["bootstrap_repeats"],
        seed=config["seed"],
        percentiles=tuple(config["bootstrap_ci_percentiles"]),
    )
    policy_config = config["policy"]
    frontiers = {model: policy_frontier(y, p) for model, p in selected.items()}
    scenario_rows = []
    for model, p in selected.items():
        for lgd, margin, costs, appetite in product(
            policy_config["lgd"],
            policy_config["margin"],
            policy_config["costs"],
            policy_config["risk_appetite_expected_br"],
        ):
            scenario_rows.append(
                {
                    "model": model,
                    **choose_policy(
                        y, p, lgd=lgd, margin=margin, costs=costs, appetite=appetite
                    ),
                }
            )
    base = policy_config["base"]
    base_policies = {
        model: next(
            row
            for row in scenario_rows
            if row["model"] == model
            and all(
                row[key if key != "risk_appetite_expected_br" else key] == value
                for key, value in base.items()
            )
        )
        for model in selected
    }
    shared_counts = common_attainable_counts(
        frontiers, len(y), policy_config["equal_volume_target_rates"]
    )
    equal_volume = [
        {
            "model": model,
            **row,
            **evaluate_policy(
                frontier,
                row["approved"],
                lgd=base["lgd"],
                margin=base["margin"],
                costs=base["costs"],
                total=len(y),
            ),
        }
        for row in shared_counts
        for model, frontier in frontiers.items()
    ]
    equal_volume_diagnostic = [
        {
            "model": model,
            "target_rate": target,
            **fractional_volume_diagnostic(
                y,
                probability,
                int(round(target * len(y))),
                lgd=base["lgd"],
                margin=base["margin"],
                costs=base["costs"],
            ),
        }
        for target in policy_config["equal_volume_target_rates"]
        for model, probability in selected.items()
    ]
    policy_curve = []
    for model, frontier in frontiers.items():
        counts = frontier["approved"]
        indices = np.unique(
            np.linspace(0, len(counts) - 1, min(101, len(counts)), dtype=int)
        )
        for index in indices:
            policy_curve.append(
                {
                    "model": model,
                    **evaluate_policy(
                        frontier,
                        int(counts[index]),
                        lgd=base["lgd"],
                        margin=base["margin"],
                        costs=base["costs"],
                        total=len(y),
                    ),
                }
            )
    hashes = {}
    for name, payload in (
        ("monitoring_reference.json", reference),
        ("validation_raw.json", raw_validation),
        ("development_validation.json", development),
        (
            "bootstrap_gini.json",
            {
                "pairs": bootstrap,
                "conditional_on_fixed_predictions": True,
                "does_not_fully_capture_temporal_dependence_or_model_selection": True,
            },
        ),
        ("monitoring_immediate.json", {"pd": immediate, "factors": factor_drift}),
        ("monitoring_backtesting.json", backtesting),
        (
            "policy_scenarios.json",
            {
                "scenarios": scenario_rows,
                "base_policies": base_policies,
                "equal_volume": equal_volume,
                "equal_volume_diagnostic": equal_volume_diagnostic,
                "common_counts": shared_counts,
                "base_curve": policy_curve,
                "economics_are_unit_ead_scenarios_not_money": True,
                "observed_outcome_is_conditional_on_labeled_population": True,
                "fractional_tie_comparison_is_not_executable_policy": True,
            },
        ),
    ):
        _save_json(output, name, payload, hashes)
    frozen = {
        "run_hash": run_hash,
        "created_from": (
            "Train 50-71, raw Validation 72-80, "
            "development Calibration 84-85; no OOT access"
        ),
        "input_schema": names,
        "input_sha256": input_hashes,
        "models_and_calibrators": bundle_identity,
        "config": config,
        "reference_bins_sha256": hashes["monitoring_reference.json"],
        "base_scenario_cutoffs": {
            model: value["cutoff"] for model, value in base_policies.items()
        },
        "scenario_policy_sha256": hashes["policy_scenarios.json"],
        "oot_comparison_rules": config["oot_evaluation"],
        "artifact_sha256": hashes,
        "versions": package_versions(),
        "development_is_not_independent": True,
    }
    frozen["freeze_id"] = freeze_digest(frozen)
    atomic_json(freeze_path, frozen)
    return frozen
