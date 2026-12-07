"""Sequential local FAST/STANDARD runs for research baselines M00/M01/M02."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from .baselines import (
    binary_smoke_metrics,
    load_p2_config,
    make_baseline,
    probability_distribution,
    weekly_binary_metrics,
)
from .benchmark import _sample_train, _synthetic_marts, _validate_mart
from .compute import (
    atomic_json,
    git_context,
    hardware_snapshot,
    limit_threads,
    load_compute_config,
    load_profile,
    package_versions,
    sampled_peak_rss,
    sha256_file,
    stable_hash,
)
from .mart_validation import prepare_research_inputs
from .temporal_marts import research_predictors

MODEL_IDS = ("M00", "M01", "M02")
SOURCE_PATHS = (
    "pyproject.toml",
    "configs/research_features.yaml",
    "configs/baseline_p2.yaml",
    "configs/compute/local.yaml",
    "configs/compute/profiles.yaml",
    "src/credit_risk/baselines.py",
    "src/credit_risk/baseline_fast.py",
    "src/credit_risk/benchmark.py",
    "src/credit_risk/compute.py",
    "src/credit_risk/mart_validation.py",
    "src/credit_risk/temporal_marts.py",
    "scripts/run_baseline_fast.py",
)


def _input_marts(root: Path, mode: str, names: list[str], seed: int):
    if mode == "synthetic":
        train, validation, dataset_hash = _synthetic_marts(names, seed)
        hashes = {"synthetic_generator": dataset_hash}
    elif mode == "research":
        data_root = root / "data/processed"
        train_path = data_root / "feature_mart_train.parquet"
        validation_path = data_root / "feature_mart_validation.parquet"
        hashes = {
            "train_mart": sha256_file(train_path),
            "validation_mart": sha256_file(validation_path),
        }
        train = pd.read_parquet(train_path)
        validation = pd.read_parquet(validation_path)
        if len(train) != 310689 or len(validation) != 80614:
            raise ValueError("Research mart counts differ from approved split")
        registry = pd.read_csv(data_root / "04_feature_registry.csv")
        derived = pd.read_csv(data_root / "04_derived_feature_spec.csv")
        for mart, first, last in ((train, 50, 71), (validation, 72, 80)):
            prepare_research_inputs(
                mart,
                names,
                registry,
                derived,
                first_week=first,
                last_week=last,
                expected_rows=len(mart),
            )
        hashes["registry"] = sha256_file(data_root / "04_feature_registry.csv")
        hashes["derived_spec"] = sha256_file(data_root / "04_derived_feature_spec.csv")
    else:
        raise ValueError("Unsupported baseline dataset mode")
    _validate_mart(train, names, 50, 71)
    _validate_mart(validation, names, 72, 80)
    return train, validation, hashes


def _p2_indicator_correlations(model, x_train: pd.DataFrame) -> dict:
    """Inspect only Train indicator columns; no selection is made from this."""
    advanced = model.named_steps["advanced"]
    new_names = [f"{name}__missing" for name in advanced.missing_sources_] + [
        f"{name}__minus_one" for name in advanced.special_sources_
    ]
    existing_names = [
        flag for _, flag in (*advanced.existing_missing, *advanced.existing_special)
    ]
    indicators = advanced.transform(x_train)[new_names + existing_names].astype(float)
    correlation = indicators.corr()
    pairs = []
    for i, left in enumerate(indicators.columns):
        for right in indicators.columns[i + 1 :]:
            value = correlation.loc[left, right]
            if pd.notna(value) and abs(value) >= 0.9:
                pairs.append({"left": left, "right": right, "pearson_r": float(value)})
    return {
        "columns": indicators.columns.tolist(),
        "high_abs_correlation_threshold": 0.9,
        "high_abs_correlation_pairs": pairs,
        "note": "Train-only diagnostic; no feature selection",
    }


def _trial(
    model_id: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
    train_week: pd.Series,
    validation_week: pd.Series,
    names: list[str],
    p2_config: dict,
    max_iter: int,
    seed: int,
    threads: int,
    run_directory: Path,
    run_hash: str,
    depth: str,
) -> dict:
    result_path = run_directory / f"{model_id}.json"
    model_path = run_directory / f"{model_id}.joblib"
    prediction_paths = {
        split: run_directory / f"{model_id}.{split}_predictions.parquet"
        for split in ("train", "validation")
    }
    trial_hash = stable_hash({"run_hash": run_hash, "model_id": model_id})
    if result_path.exists() and model_path.exists():
        previous = json.loads(result_path.read_text(encoding="utf-8"))
        if (
            previous.get("complete") is True
            and previous.get("trial_hash") == trial_hash
            and previous.get("model_sha256") == sha256_file(model_path)
            and (
                depth == "FAST"
                or all(
                    path.exists()
                    and previous.get("prediction_sha256", {}).get(split)
                    == sha256_file(path)
                    for split, path in prediction_paths.items()
                )
            )
        ):
            return {"model_id": model_id, "status": "resumed"}
    model = make_baseline(
        model_id, names, max_iter=max_iter, seed=seed, p2_config=p2_config
    )
    starting_rss = psutil.Process().memory_info().rss
    with threadpool_limits(limits=threads), sampled_peak_rss() as ram:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = time.perf_counter()
            model.fit(x_train, y_train)
            fit_seconds = time.perf_counter() - start
        for warning in caught:
            warnings.warn(str(warning.message), warning.category, stacklevel=2)
        if model.named_steps["classifier"].classes_.tolist() != [0, 1]:
            raise ValueError("Baseline classes must be ordered [0, 1]")
        start = time.perf_counter()
        probability = model.predict_proba(x_validation)[:, 1]
        predict_seconds = time.perf_counter() - start
        train_probability = None
        train_predict_seconds = None
        if depth == "STANDARD":
            start = time.perf_counter()
            train_probability = model.predict_proba(x_train)[:, 1]
            train_predict_seconds = time.perf_counter() - start
        temporary = run_directory / f"{model_id}.joblib.tmp"
        joblib.dump(model, temporary, compress=3)
        reloaded = joblib.load(temporary)
        np.testing.assert_allclose(
            reloaded.predict_proba(x_validation.head(10))[:, 1],
            probability[:10],
            rtol=0,
            atol=1e-12,
        )
        if train_probability is not None:
            np.testing.assert_allclose(
                reloaded.predict_proba(x_train.head(10))[:, 1],
                train_probability[:10],
                rtol=0,
                atol=1e-12,
            )
    temporary.replace(model_path)
    train_metrics = None
    weekly_validation = None
    prediction_sha256 = {}
    prediction_bytes = {}
    indicator_correlations = None
    if depth == "STANDARD":
        train_metrics = binary_smoke_metrics(y_train, train_probability)
        weekly_validation = weekly_binary_metrics(
            validation_week, y_validation, probability
        )
        for split, labels, weeks, scores in (
            ("train", y_train, train_week, train_probability),
            ("validation", y_validation, validation_week, probability),
        ):
            frame = pd.DataFrame(
                {
                    "row_index": np.arange(len(labels), dtype=np.int64),
                    "WEEK_NUM": weeks.to_numpy(),
                    "target": labels.to_numpy(),
                    "probability_bad": scores,
                }
            )
            path = prediction_paths[split]
            temporary_predictions = path.with_suffix(".parquet.tmp")
            frame.to_parquet(temporary_predictions, index=False, engine="pyarrow")
            temporary_predictions.replace(path)
            prediction_sha256[split] = sha256_file(path)
            prediction_bytes[split] = path.stat().st_size
        if model_id == "M02":
            indicator_correlations = _p2_indicator_correlations(model, x_train)
    classifier = model.named_steps["classifier"]
    if model_id == "M00":
        output_names = names
        lineage = {name: {"source": name, "operation": "identity"} for name in names}
        coefficients = None
        convergence = None
        learned_preprocessing = None
    else:
        output_names = model[:-1].get_feature_names_out().tolist()
        if model_id == "M02":
            advanced = model.named_steps["advanced"]
            lineage = advanced.lineage_
            missing_sources = list(advanced.missing_sources_)
            special_sources = list(advanced.special_sources_)
        else:
            lineage = {
                name: {"source": name, "operation": "identity"} for name in names
            }
            missing_sources = []
            special_sources = []
        lineage = {
            name: {**lineage[name], "learned_steps": "median_impute,standard_scale"}
            for name in output_names
        }
        coefficients = {
            "intercept": float(classifier.intercept_[0]),
            "by_feature": dict(
                zip(output_names, classifier.coef_[0].tolist(), strict=True)
            ),
        }
        convergence = {
            "n_iter": int(classifier.n_iter_[0]),
            "max_iter": max_iter,
            "warning": any(issubclass(w.category, ConvergenceWarning) for w in caught),
        }
        imputer = model.named_steps["impute"]
        scaler = model.named_steps["scale"]
        learned_preprocessing = {
            "median_by_feature": dict(
                zip(output_names, imputer.statistics_.tolist(), strict=True)
            ),
            "mean_by_feature": dict(
                zip(output_names, scaler.mean_.tolist(), strict=True)
            ),
            "scale_by_feature": dict(
                zip(output_names, scaler.scale_.tolist(), strict=True)
            ),
        }
    result = {
        "complete": True,
        "model_id": model_id,
        "depth": depth,
        "trial_hash": trial_hash,
        "model_sha256": sha256_file(model_path),
        "model_bytes": model_path.stat().st_size,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "train_predict_seconds": train_predict_seconds,
        "starting_rss_bytes": starting_rss,
        "peak_rss_bytes_sampled": ram["peak_bytes"],
        "input_feature_count": len(names),
        "output_feature_count": len(output_names),
        "output_feature_names": output_names,
        "lineage": lineage,
        "preprocessing": {
            "strategy": "minimal"
            if model_id == "M00"
            else "P1"
            if model_id == "M01"
            else "P2",
            "imputation": None if model_id == "M00" else "median",
            "scaling": None if model_id == "M00" else "standard",
            "additional_missing_sources": missing_sources if model_id == "M02" else [],
            "additional_special_sources": special_sources if model_id == "M02" else [],
        },
        "coefficients": coefficients,
        "convergence": convergence,
        "learned_preprocessing": learned_preprocessing,
        "estimator_params": classifier.get_params(deep=False),
        "fit_warnings": [
            {"category": w.category.__name__, "message": str(w.message)} for w in caught
        ],
        "train_bad_rate": float(y_train.mean()),
        "train_rows": len(y_train),
        "train_metrics": train_metrics,
        "validation": binary_smoke_metrics(y_validation, probability),
        "weekly_validation": weekly_validation,
        "probability_distribution": {
            "train": probability_distribution(train_probability)
            if train_probability is not None
            else None,
            "validation": probability_distribution(probability),
        },
        "prediction_sha256": prediction_sha256,
        "prediction_bytes": prediction_bytes,
        "p2_indicator_correlations": indicator_correlations,
        "threads": threads,
    }
    atomic_json(result_path, result)
    return {"model_id": model_id, "status": "completed"}


def run_baseline(
    root: Path,
    *,
    depth: str = "FAST",
    mode: str = "synthetic",
    seed: int = 42,
) -> dict:
    root = root.resolve()
    config = load_compute_config(root / "configs/compute/local.yaml", root)
    profile = load_profile(root / "configs/compute/profiles.yaml", depth)
    if config.environment != "LOCAL" or config.device != "cpu" or config.threads > 2:
        raise ValueError("Baseline run is local CPU with at most two threads")
    if depth == "FAST" and (
        profile["logistic_max_iter"] > 200 or profile["train_fraction"] > 0.05
    ):
        raise ValueError("FAST baseline profile exceeds approved limits")
    if depth == "STANDARD" and (
        mode != "research" or profile["logistic_max_iter"] > 1000
    ):
        raise ValueError("STANDARD is limited to local research with max_iter <=1000")
    if depth not in {"FAST", "STANDARD"}:
        raise ValueError("Only FAST and STANDARD baselines are supported")
    hardware = hardware_snapshot(root)
    if hardware["ram_available_bytes"] < profile["min_available_gib"] * 1024**3:
        raise RuntimeError(f"Insufficient available RAM for {depth} preflight")
    if hardware["disk_free_bytes"] < 1024**3:
        raise RuntimeError("Less than 1 GiB disk available for artifacts")
    limit_threads(config.threads)
    names = research_predictors(root)
    p2_config = load_p2_config(root / "configs/baseline_p2.yaml", names)
    train_mart, validation_mart, data_hashes = _input_marts(root, mode, names, seed)
    diagnostics = {
        name: {
            "null_count": int(train_mart[name].isna().sum()),
            "minus_one_count": int(train_mart[name].eq(-1).sum()),
        }
        for name in p2_config["raw_names"]
    }
    if depth == "FAST":
        train_mart = _sample_train(train_mart, profile["train_fraction"], seed)
    train_case_id_hash = stable_hash(train_mart.case_id.tolist())
    validation_case_id_hash = stable_hash(validation_mart.case_id.tolist())
    train_week = train_mart["WEEK_NUM"].copy()
    validation_week = validation_mart["WEEK_NUM"].copy()
    x_train, y_train = _validate_mart(train_mart, names, 50, 71)
    x_validation, y_validation = _validate_mart(validation_mart, names, 72, 80)
    del train_mart, validation_mart
    if y_train.nunique() != 2 or y_validation.nunique() != 2:
        raise ValueError("Both target classes are needed for baseline metrics")
    source_hashes = {path: sha256_file(root / path) for path in SOURCE_PATHS}
    identity = {
        "environment": "LOCAL",
        "depth": depth,
        "dataset_mode": mode,
        "data_hashes": data_hashes,
        "source_hashes": source_hashes,
        "git": git_context(root),
        "versions": package_versions(),
        "profile": profile,
        "seed": seed,
        "threads": config.threads,
        "feature_names": names,
        "p2_config": p2_config,
        "train_case_id_hash": train_case_id_hash,
        "validation_case_id_hash": validation_case_id_hash,
    }
    run_hash = stable_hash(identity)
    directory = (
        config.artifact_root.parent / f"baseline_{depth.lower()}" / run_hash[:16]
    )
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    manifest = {
        **identity,
        "run_hash": run_hash,
        "hardware_at_start": hardware,
        "train_rows": len(x_train),
        "validation_rows": len(x_validation),
        "train_diagnostics": diagnostics,
        "peak_rss_method": (
            "50 ms RSS sampling; children included when permissions allow"
        ),
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("run_hash") != run_hash:
            raise ValueError("Existing baseline run identity differs")
    else:
        atomic_json(manifest_path, manifest)
    trials = []
    for model_id in MODEL_IDS:
        trials.append(
            _trial(
                model_id,
                x_train,
                y_train,
                x_validation,
                y_validation,
                train_week,
                validation_week,
                names,
                p2_config,
                profile["logistic_max_iter"],
                seed,
                config.threads,
                directory,
                run_hash,
                depth,
            )
        )
    return {"run_directory": str(directory), "trials": trials}


def run_baseline_fast(root: Path, mode: str = "synthetic", seed: int = 42) -> dict:
    """Keep the TASK-010A entry point on the shared runner."""
    return run_baseline(root, depth="FAST", mode=mode, seed=seed)
