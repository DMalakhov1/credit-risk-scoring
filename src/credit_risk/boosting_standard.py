"""Sequential, checkpointed local STANDARD trials for native M05 and M07."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import yaml
from threadpoolctl import threadpool_limits

from .baseline_fast import _input_marts
from .baselines import (
    binary_smoke_metrics,
    probability_distribution,
    weekly_binary_metrics,
)
from .benchmark import NativeNumericModel, _validate_mart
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
from .temporal_marts import research_predictors

SOURCE_PATHS = (
    "pyproject.toml",
    "configs/research_features.yaml",
    "configs/compute/local.yaml",
    "configs/compute/profiles.yaml",
    "configs/boosting_standard.yaml",
    "src/credit_risk/baselines.py",
    "src/credit_risk/baseline_fast.py",
    "src/credit_risk/benchmark.py",
    "src/credit_risk/compute.py",
    "src/credit_risk/mart_validation.py",
    "src/credit_risk/temporal_marts.py",
    "src/credit_risk/boosting_standard.py",
    "scripts/run_boosting_standard.py",
)


def _fixed_settings(root: Path, profile: dict) -> dict:
    settings = yaml.safe_load((root / "configs/boosting_standard.yaml").read_text())
    if (
        settings
        != {
            "max_trees": profile["max_trees"],
            "max_depth": profile["max_depth"],
            "learning_rate": 0.05,
            "early_stopping_rounds": 30,
            "seed": 42,
            "threads": 2,
            "catboost_eval_metric": "AUC",
            "xgboost_eval_metric": "logloss",
            "tree_method": "hist",
        }
        or settings["max_trees"] > 400
        or settings["max_depth"] > 4
    ):
        raise ValueError("STANDARD boosting settings differ from fixed limits")
    return settings


def _reference(
    root: Path, names: list[str], hashes: dict, train_hash: str, validation_hash: str
) -> dict:
    references = (
        root / "data/processed/baseline_standard/167b23af691a1527",
        root / "data/processed/p3_standard/0c9ece194f8f25e2",
    )
    result = {}
    for path in references:
        manifest = json.loads((path / "manifest.json").read_text())
        if (
            manifest["feature_names"] != names
            or manifest["data_hashes"] != hashes
            or manifest["train_case_id_hash"] != train_hash
            or manifest["validation_case_id_hash"] != validation_hash
            or manifest["train_rows"] != 310689
            or manifest["validation_rows"] != 80614
            or manifest["seed"] != 42
            or manifest["threads"] != 2
        ):
            raise ValueError("Historical STANDARD rows or schema differ")
        result[path.name] = manifest["run_hash"]
    return result


def _complete(directory: Path, model_id: str, run_hash: str) -> bool:
    path = directory / f"{model_id}.json"
    model = directory / f"{model_id}.joblib"
    if not path.exists() or not model.exists():
        return False
    result = json.loads(path.read_text())
    return bool(
        result.get("complete") is True
        and result.get("run_hash") == run_hash
        and result.get("model_sha256") == sha256_file(model)
        and all(
            (directory / f"{model_id}.{split}_predictions.parquet").exists()
            and result.get("prediction_sha256", {}).get(split)
            == sha256_file(directory / f"{model_id}.{split}_predictions.parquet")
            for split in ("train", "validation")
        )
    )


def _trial(
    directory: Path,
    run_hash: str,
    model_id: str,
    names: list[str],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    train_week: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
    validation_week: pd.Series,
    settings: dict,
) -> str:
    if _complete(directory, model_id, run_hash):
        return "resumed"
    model = NativeNumericModel(
        model_id,
        names,
        device="cpu",
        threads=2,
        trees=settings["max_trees"],
        depth=settings["max_depth"],
        early_stopping_rounds=settings["early_stopping_rounds"],
        seed=42,
    )
    starting_rss = psutil.Process().memory_info().rss
    with threadpool_limits(limits=2), sampled_peak_rss() as ram:
        start = time.perf_counter()
        model.fit(x_train, y_train, x_validation, y_validation)
        fit_seconds = time.perf_counter() - start
        if model.model.classes_.tolist() != [0, 1]:
            raise ValueError("Tree classes must be [0, 1]")
        start = time.perf_counter()
        validation_probability = model.predict_proba(x_validation)[:, 1]
        predict_seconds = time.perf_counter() - start
        start = time.perf_counter()
        train_probability = model.predict_proba(x_train)[:, 1]
        train_predict_seconds = time.perf_counter() - start
        temp = directory / f"{model_id}.joblib.tmp"
        joblib.dump(model, temp, compress=3)
        reloaded = joblib.load(temp)
        np.testing.assert_allclose(
            reloaded.predict_proba(x_validation.head(10))[:, 1],
            validation_probability[:10],
            rtol=0,
            atol=1e-10,
        )
    temp.replace(directory / f"{model_id}.joblib")
    prediction_sha256 = {}
    prediction_bytes = {}
    for split, labels, weeks, scores in (
        ("train", y_train, train_week, train_probability),
        ("validation", y_validation, validation_week, validation_probability),
    ):
        path = directory / f"{model_id}.{split}_predictions.parquet"
        temporary = path.with_suffix(".parquet.tmp")
        pd.DataFrame(
            {
                "row_index": np.arange(len(labels), dtype=np.int64),
                "WEEK_NUM": weeks.to_numpy(),
                "target": labels.to_numpy(),
                "probability_bad": scores,
            }
        ).to_parquet(temporary, index=False)
        temporary.replace(path)
        prediction_sha256[split] = sha256_file(path)
        prediction_bytes[split] = path.stat().st_size
    best_iteration = int(
        model.model.get_best_iteration()
        if model_id == "M05"
        else model.model.best_iteration
    )
    importance = (
        model.model.get_feature_importance()
        if model_id == "M05"
        else model.model.feature_importances_
    )
    if len(importance) != len(names) or not np.isfinite(importance).all():
        raise ValueError("Feature importance does not match the fixed input schema")
    result = {
        "complete": True,
        "depth": "STANDARD",
        "model_id": model_id,
        "run_hash": run_hash,
        "model_sha256": sha256_file(directory / f"{model_id}.joblib"),
        "model_bytes": (directory / f"{model_id}.joblib").stat().st_size,
        "prediction_sha256": prediction_sha256,
        "prediction_bytes": prediction_bytes,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "train_predict_seconds": train_predict_seconds,
        "starting_rss_bytes": starting_rss,
        "peak_rss_bytes_sampled": ram["peak_bytes"],
        "train_rows": len(y_train),
        "validation_rows": len(y_validation),
        "input_feature_count": len(names),
        "output_feature_count": len(names),
        "output_feature_names": names,
        "lineage": {
            name: {"source": name, "operation": "native_numeric_float32"}
            for name in names
        },
        "estimator_params": model.model.get_params(),
        "early_stopping": {
            "rounds": settings["early_stopping_rounds"],
            "best_iteration_zero_based": best_iteration,
            "effective_trees": int(
                model.model.tree_count_ if model_id == "M05" else best_iteration + 1
            ),
        },
        "feature_importance": dict(
            zip(names, np.asarray(importance, dtype=float).tolist(), strict=True)
        ),
        "train_metrics": binary_smoke_metrics(y_train, train_probability),
        "validation": binary_smoke_metrics(y_validation, validation_probability),
        "weekly_validation": weekly_binary_metrics(
            validation_week, y_validation, validation_probability
        ),
        "probability_distribution": {
            "train": probability_distribution(train_probability),
            "validation": probability_distribution(validation_probability),
        },
        "threads": 2,
    }
    atomic_json(directory / f"{model_id}.json", result)
    return "completed"


def run_boosting_standard(root: Path, *, model_id: str) -> dict:
    if model_id not in {"M05", "M07"}:
        raise ValueError("Only M05 and M07 STANDARD are approved")
    root = root.resolve()
    compute = load_compute_config(root / "configs/compute/local.yaml", root)
    profile = load_profile(root / "configs/compute/profiles.yaml", "STANDARD")
    settings = _fixed_settings(root, profile)
    if (compute.environment, compute.device, compute.threads) != ("LOCAL", "cpu", 2):
        raise ValueError("STANDARD boosting requires LOCAL CPU and two threads")
    hardware = hardware_snapshot(root)
    if hardware["ram_available_bytes"] < 4 * 1024**3:
        available = hardware["ram_available_bytes"] / 1024**3
        raise RuntimeError(
            f"STANDARD preflight requires >=4 GiB available RAM; got {available:.3f}"
        )
    if hardware["disk_free_bytes"] < 1024**3:
        raise RuntimeError("STANDARD preflight requires >=1 GiB free disk")
    limit_threads(2)
    names = research_predictors(root)
    train_mart, validation_mart, hashes = _input_marts(root, "research", names, 42)
    train_hash = stable_hash(train_mart.case_id.tolist())
    validation_hash = stable_hash(validation_mart.case_id.tolist())
    train_week = train_mart.WEEK_NUM.copy()
    validation_week = validation_mart.WEEK_NUM.copy()
    x_train, y_train = _validate_mart(train_mart, names, 50, 71)
    x_validation, y_validation = _validate_mart(validation_mart, names, 72, 80)
    del train_mart, validation_mart
    reference = _reference(root, names, hashes, train_hash, validation_hash)
    identity = {
        "environment": "LOCAL",
        "depth": "STANDARD",
        "dataset_mode": "research",
        "data_hashes": hashes,
        "source_hashes": {name: sha256_file(root / name) for name in SOURCE_PATHS},
        "git": git_context(root),
        "versions": package_versions(),
        "profile": profile,
        "boosting_settings": settings,
        "seed": 42,
        "threads": 2,
        "feature_names": names,
        "train_case_id_hash": train_hash,
        "validation_case_id_hash": validation_hash,
        "reference_runs": reference,
    }
    run_hash = stable_hash(identity)
    directory = root / "data/processed/boosting_standard" / run_hash[:16]
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())["run_hash"] != run_hash:
            raise ValueError("Existing boosting run identity differs")
    else:
        atomic_json(
            manifest_path,
            {
                **identity,
                "run_hash": run_hash,
                "hardware_at_start": hardware,
                "train_rows": len(x_train),
                "validation_rows": len(x_validation),
                "peak_rss_method": "50 ms process and child RSS sampling",
            },
        )
    status = _trial(
        directory,
        run_hash,
        model_id,
        names,
        x_train,
        y_train,
        train_week,
        x_validation,
        y_validation,
        validation_week,
        settings,
    )
    return {"run_directory": str(directory), "model_id": model_id, "status": status}
