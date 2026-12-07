"""One local FAST M03 trial using the existing mart, sampling and metric helpers."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import psutil
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .baseline_fast import _input_marts
from .baselines import NumericSchemaGuard, binary_smoke_metrics
from .benchmark import _sample_train, _validate_mart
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
from .p3 import P3OptimalWoE, TimedLogisticRegression, load_p3_config
from .temporal_marts import research_predictors

SOURCE_PATHS = (
    "pyproject.toml",
    "configs/research_features.yaml",
    "configs/p3_binning.yaml",
    "configs/compute/local.yaml",
    "configs/compute/profiles.yaml",
    "src/credit_risk/baselines.py",
    "src/credit_risk/baseline_fast.py",
    "src/credit_risk/benchmark.py",
    "src/credit_risk/compute.py",
    "src/credit_risk/mart_validation.py",
    "src/credit_risk/temporal_marts.py",
    "src/credit_risk/woe.py",
    "src/credit_risk/p3.py",
    "src/credit_risk/p3_fast.py",
    "scripts/run_p3_fast.py",
)


def _check_historical_fast(
    root: Path,
    mode: str,
    names: list[str],
    data_hashes: dict,
    sample_hash: str,
    seed: int,
    threads: int,
    profile: dict,
) -> dict | None:
    if mode != "research":
        return None
    path = root / "data/processed/baseline_fast/407d2e74b9ca9640"
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if not (
        manifest["dataset_mode"] == "research"
        and manifest["depth"] == "FAST"
        and manifest["feature_names"] == names
        and manifest["data_hashes"] == data_hashes
        and manifest["train_sample_case_id_hash"] == sample_hash
        and manifest["seed"] == seed
        and manifest["threads"] == threads
        and manifest["profile"] == profile
        and manifest["train_rows"] == 15531
        and manifest["validation_rows"] == 80614
    ):
        raise ValueError("M03 input or FAST settings differ from saved M01/M02")
    m01 = json.loads((path / "M01.json").read_text(encoding="utf-8"))
    m02 = json.loads((path / "M02.json").read_text(encoding="utf-8"))
    if m01["estimator_params"] != m02["estimator_params"]:
        raise ValueError("Saved M01/M02 LogisticRegression settings differ")
    for model_id, trial in (("M01", m01), ("M02", m02)):
        if (
            trial["model_sha256"] != sha256_file(path / f"{model_id}.joblib")
            or trial["train_rows"] != manifest["train_rows"]
            or trial["validation"]["rows"] != manifest["validation_rows"]
        ):
            raise ValueError(f"Saved {model_id} trial is incomplete or modified")
    return {
        "baseline_directory": str(path),
        "baseline_run_hash": manifest["run_hash"],
        "train_sample_case_id_hash": sample_hash,
        "m01_model_sha256": m01["model_sha256"],
        "m02_model_sha256": m02["model_sha256"],
        "estimator_params": m01["estimator_params"],
    }


def run_p3_fast(root: Path, *, mode: str = "synthetic", seed: int = 42) -> dict:
    root = root.resolve()
    config = load_compute_config(root / "configs/compute/local.yaml", root)
    profile = load_profile(root / "configs/compute/profiles.yaml", "FAST")
    if (
        config.environment != "LOCAL"
        or config.device != "cpu"
        or not 1 <= config.threads <= 2
        or profile["train_fraction"] != 0.05
        or profile["logistic_max_iter"] != 200
    ):
        raise ValueError("M03 requires approved LOCAL CPU FAST settings")
    hardware = hardware_snapshot(root)
    if hardware["ram_available_bytes"] < profile["min_available_gib"] * 1024**3:
        raise RuntimeError("Insufficient available RAM for M03 FAST")
    if hardware["disk_free_bytes"] < 1024**3:
        raise RuntimeError("Less than 1 GiB disk available for M03 artifacts")
    limit_threads(config.threads)
    names = research_predictors(root)
    p3_config = load_p3_config(root / "configs/p3_binning.yaml", names)
    train_mart, validation_mart, data_hashes = _input_marts(root, mode, names, seed)
    train_mart = _sample_train(train_mart, profile["train_fraction"], seed)
    sample_hash = stable_hash(train_mart.case_id.tolist())
    validation_hash = stable_hash(validation_mart.case_id.tolist())
    x_train, y_train = _validate_mart(train_mart, names, 50, 71)
    x_validation, y_validation = _validate_mart(validation_mart, names, 72, 80)
    del train_mart, validation_mart
    if y_train.nunique() != 2 or y_validation.nunique() != 2:
        raise ValueError("Both target classes are required")
    reference = _check_historical_fast(
        root, mode, names, data_hashes, sample_hash, seed, config.threads, profile
    )
    model = Pipeline(
        [
            ("schema", NumericSchemaGuard(tuple(names))),
            ("binning", P3OptimalWoE(tuple(names), p3_config)),
            (
                "classifier",
                TimedLogisticRegression(
                    max_iter=profile["logistic_max_iter"],
                    random_state=seed,
                    class_weight=None,
                ),
            ),
        ]
    )
    if (
        reference is not None
        and model.named_steps["classifier"].get_params(deep=False)
        != reference["estimator_params"]
    ):
        raise ValueError("M03 LogisticRegression settings differ from M01/M02")
    source_hashes = {path: sha256_file(root / path) for path in SOURCE_PATHS}
    identity = {
        "environment": "LOCAL",
        "depth": "FAST",
        "dataset_mode": mode,
        "data_hashes": data_hashes,
        "source_hashes": source_hashes,
        "git": git_context(root),
        "versions": package_versions(),
        "profile": profile,
        "seed": seed,
        "threads": config.threads,
        "feature_names": names,
        "p3_config": p3_config,
        "train_sample_case_id_hash": sample_hash,
        "validation_case_id_hash": validation_hash,
        "reference_fast": reference,
    }
    run_hash = stable_hash(identity)
    directory = root / "data/processed/p3_fast" / run_hash[:16]
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    manifest = {
        **identity,
        "run_hash": run_hash,
        "hardware_at_start": hardware,
        "train_rows": len(x_train),
        "validation_rows": len(x_validation),
        "peak_rss_method": "50 ms process and child RSS sampling",
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["run_hash"] != run_hash:
            raise ValueError("Existing M03 manifest identity differs")
    else:
        atomic_json(manifest_path, manifest)
    result_path = directory / "M03.json"
    model_path = directory / "M03.joblib"
    if result_path.exists() and model_path.exists():
        previous = json.loads(result_path.read_text(encoding="utf-8"))
        if (
            previous.get("complete") is True
            and previous.get("run_hash") == run_hash
            and previous.get("model_sha256") == sha256_file(model_path)
        ):
            return {"run_directory": str(directory), "status": "resumed"}
    starting_rss = psutil.Process().memory_info().rss
    with threadpool_limits(limits=config.threads), sampled_peak_rss() as ram:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = time.perf_counter()
            model.fit(x_train, y_train)
            fit_seconds = time.perf_counter() - start
        for warning in caught:
            warnings.warn(str(warning.message), warning.category, stacklevel=2)
        classifier = model.named_steps["classifier"]
        binning = model.named_steps["binning"]
        if classifier.classes_.tolist() != [0, 1]:
            raise ValueError("M03 classes must be ordered [0, 1]")
        output_names = binning.get_feature_names_out().tolist()
        if len(output_names) != len(names):
            raise ValueError("M03 lost an input factor")
        start = time.perf_counter()
        probability = model.predict_proba(x_validation)[:, 1]
        predict_seconds = time.perf_counter() - start
        temporary = directory / "M03.joblib.tmp"
        joblib.dump(model, temporary, compress=3)
        reloaded = joblib.load(temporary)
        np.testing.assert_allclose(
            reloaded.predict_proba(x_validation.head(10))[:, 1],
            probability[:10],
            rtol=0,
            atol=1e-12,
        )
    temporary.replace(model_path)
    result = {
        "complete": True,
        "model_id": "M03",
        "run_hash": run_hash,
        "model_sha256": sha256_file(model_path),
        "model_bytes": model_path.stat().st_size,
        "fit_seconds": fit_seconds,
        "binning_fit_seconds": binning.fit_seconds_,
        "logistic_fit_seconds": classifier.fit_seconds_,
        "predict_seconds": predict_seconds,
        "starting_rss_bytes": starting_rss,
        "peak_rss_bytes_sampled": ram["peak_bytes"],
        "train_rows": len(x_train),
        "train_bad_rate": float(y_train.mean()),
        "validation": binary_smoke_metrics(y_validation, probability),
        "input_feature_count": len(names),
        "output_feature_count": len(output_names),
        "output_feature_names": output_names,
        "lineage": binning.lineage_,
        "binning_diagnostics": binning.tables_,
        "coefficients": {
            "intercept": float(classifier.intercept_[0]),
            "by_feature": dict(
                zip(output_names, classifier.coef_[0].tolist(), strict=True)
            ),
        },
        "convergence": {
            "n_iter": int(classifier.n_iter_[0]),
            "max_iter": profile["logistic_max_iter"],
            "warning": any(issubclass(w.category, ConvergenceWarning) for w in caught),
        },
        "estimator_params": classifier.get_params(deep=False),
        "fit_warnings": [
            {"category": w.category.__name__, "message": str(w.message)} for w in caught
        ],
        "threads": config.threads,
    }
    atomic_json(result_path, result)
    return {"run_directory": str(directory), "status": "completed"}
