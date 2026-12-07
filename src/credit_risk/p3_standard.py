"""Checkpointed local STANDARD M03/M04 with Train-only WoE selection."""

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
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .baseline_fast import _input_marts
from .baselines import (
    NumericSchemaGuard,
    binary_smoke_metrics,
    probability_distribution,
    weekly_binary_metrics,
)
from .benchmark import _validate_mart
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
from .p3_fast import SOURCE_PATHS as P3_SOURCE_PATHS
from .temporal_marts import research_predictors
from .woe_selection import TrainWoESelector, train_woe_diagnostics

SOURCE_PATHS = (
    *P3_SOURCE_PATHS,
    "src/credit_risk/woe_selection.py",
    "src/credit_risk/p3_standard.py",
    "scripts/run_p3_standard.py",
)
BASELINE_ID = "167b23af691a1527"


def _reference_standard(
    root: Path,
    names: list[str],
    hashes: dict,
    train_hash: str,
    validation_hash: str,
    profile: dict,
    threads: int,
) -> dict:
    directory = root / "data/processed/baseline_standard" / BASELINE_ID
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if not (
        manifest["dataset_mode"] == "research"
        and manifest["depth"] == "STANDARD"
        and manifest["feature_names"] == names
        and manifest["data_hashes"] == hashes
        and manifest["train_case_id_hash"] == train_hash
        and manifest["validation_case_id_hash"] == validation_hash
        and manifest["profile"] == profile
        and manifest["seed"] == 42
        and manifest["threads"] == threads
        and manifest["train_rows"] == 310689
        and manifest["validation_rows"] == 80614
    ):
        raise ValueError("STANDARD inputs differ from saved M00-M02")
    saved = {}
    for model_id in ("M00", "M01", "M02"):
        trial = json.loads((directory / f"{model_id}.json").read_text(encoding="utf-8"))
        if not trial["complete"] or trial["model_sha256"] != sha256_file(
            directory / f"{model_id}.joblib"
        ):
            raise ValueError(f"Saved {model_id} model hash differs")
        for split in ("train", "validation"):
            path = directory / f"{model_id}.{split}_predictions.parquet"
            if trial["prediction_sha256"][split] != sha256_file(path):
                raise ValueError(f"Saved {model_id} {split} predictions differ")
        saved[model_id] = trial
    if saved["M01"]["estimator_params"] != saved["M02"]["estimator_params"]:
        raise ValueError("M01/M02 LogisticRegression settings differ")
    return {
        "directory": str(directory),
        "run_hash": manifest["run_hash"],
        "estimator_params": saved["M01"]["estimator_params"],
        "model_sha256": {name: saved[name]["model_sha256"] for name in saved},
    }


def _model(names: list[str], p3_config: dict, *, selected: bool) -> Pipeline:
    steps = [
        ("schema", NumericSchemaGuard(tuple(names))),
        ("binning", P3OptimalWoE(tuple(names), p3_config)),
    ]
    if selected:
        steps.append(
            ("selection", TrainWoESelector(tuple(f"woe__{name}" for name in names)))
        )
    steps.append(
        (
            "classifier",
            TimedLogisticRegression(max_iter=1000, random_state=42, class_weight=None),
        )
    )
    return Pipeline(steps)


def _completed(directory: Path, model_id: str, run_hash: str) -> bool:
    path = directory / f"{model_id}.json"
    model = directory / f"{model_id}.joblib"
    if not path.exists() or not model.exists():
        return False
    result = json.loads(path.read_text(encoding="utf-8"))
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


def _selection_plan(
    directory: Path,
    run_hash: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    train_week: pd.Series,
    m03: Pipeline,
    m03_result: dict,
) -> dict:
    names = tuple(m03.named_steps["binning"].get_feature_names_out())
    with threadpool_limits(limits=2):
        woe_train = m03.named_steps["binning"].transform(x_train)
    selector = TrainWoESelector(names).fit(woe_train, y_train)
    iv = {
        f"woe__{name}": table["iv_smoothed"]
        for name, table in m03.named_steps["binning"].tables_.items()
    }
    before = train_woe_diagnostics(woe_train, train_week, iv)
    after = train_woe_diagnostics(
        selector.transform(woe_train),
        train_week,
        {name: iv[name] for name in selector.selected_names_},
    )
    lineage = m03.named_steps["binning"].lineage_
    plan = {
        "run_hash": run_hash,
        "m03_model_sha256": m03_result["model_sha256"],
        "rules": "constant or exact duplicate Train WoE; retain first approved input",
        "input_names": list(names),
        "selected_names": list(selector.selected_names_),
        "excluded": {
            name: {**reason, "source": lineage[name]["source"]}
            for name, reason in selector.excluded_.items()
        },
        "before": before,
        "after": after,
        "coefficient_sign_before": {
            name: int(np.sign(value))
            for name, value in m03_result["coefficients"]["by_feature"].items()
        },
        "note": "All selection evidence uses Train 50-71; Validation excluded",
    }
    plan["plan_hash"] = stable_hash(plan)
    path = directory / "selection_plan.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise ValueError("Frozen Train selection plan differs")
    else:
        atomic_json(path, plan)
    return plan


def _trial(
    directory: Path,
    run_hash: str,
    model_id: str,
    model: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    train_week: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
    validation_week: pd.Series,
    plan: dict | None,
    reference_m03: Pipeline | None,
) -> str:
    if _completed(directory, model_id, run_hash):
        return "resumed"
    start_rss = psutil.Process().memory_info().rss
    with threadpool_limits(limits=2), sampled_peak_rss() as ram:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            started = time.perf_counter()
            model.fit(x_train, y_train)
            fit_seconds = time.perf_counter() - started
        binning = model.named_steps["binning"]
        classifier = model.named_steps["classifier"]
        if classifier.classes_.tolist() != [0, 1] or len(binning.tables_) != 23:
            raise ValueError("Model classes or P3 factors differ")
        if plan is not None:
            selected = model.named_steps["selection"]
            if list(selected.selected_names_) != plan["selected_names"]:
                raise ValueError("M04 selection differs from frozen Train plan")
            for name in binning.tables_:
                left = binning.tables_[name]
                right = reference_m03.named_steps["binning"].tables_[name]
                if any(
                    left[key] != right[key]
                    for key in ("parameters", "splits", "rows", "iv_smoothed")
                ):
                    raise ValueError(f"M03/M04 fitted binning differs: {name}")
            np.testing.assert_array_equal(
                binning.transform(x_train).to_numpy(),
                reference_m03.named_steps["binning"].transform(x_train).to_numpy(),
            )
        else:
            selected = None
        started = time.perf_counter()
        validation_probability = model.predict_proba(x_validation)[:, 1]
        predict_seconds = time.perf_counter() - started
        started = time.perf_counter()
        train_probability = model.predict_proba(x_train)[:, 1]
        train_predict_seconds = time.perf_counter() - started
        temp = directory / f"{model_id}.joblib.tmp"
        joblib.dump(model, temp, compress=3)
        reloaded = joblib.load(temp)
        np.testing.assert_allclose(
            reloaded.predict_proba(x_validation.head(10))[:, 1],
            validation_probability[:10],
            rtol=0,
            atol=1e-12,
        )
    temp.replace(directory / f"{model_id}.joblib")
    output_names = (
        list(selected.selected_names_)
        if selected is not None
        else binning.get_feature_names_out().tolist()
    )
    prediction_sha256 = {}
    prediction_bytes = {}
    for split, labels, weeks, scores in (
        ("train", y_train, train_week, train_probability),
        ("validation", y_validation, validation_week, validation_probability),
    ):
        path = directory / f"{model_id}.{split}_predictions.parquet"
        temp_path = path.with_suffix(".parquet.tmp")
        pd.DataFrame(
            {
                "row_index": np.arange(len(labels), dtype=np.int64),
                "WEEK_NUM": weeks.to_numpy(),
                "target": labels.to_numpy(),
                "probability_bad": scores,
            }
        ).to_parquet(temp_path, index=False)
        temp_path.replace(path)
        prediction_sha256[split] = sha256_file(path)
        prediction_bytes[split] = path.stat().st_size
    result = {
        "complete": True,
        "model_id": model_id,
        "depth": "STANDARD",
        "run_hash": run_hash,
        "model_sha256": sha256_file(directory / f"{model_id}.joblib"),
        "model_bytes": (directory / f"{model_id}.joblib").stat().st_size,
        "prediction_sha256": prediction_sha256,
        "prediction_bytes": prediction_bytes,
        "fit_seconds": fit_seconds,
        "binning_fit_seconds": binning.fit_seconds_,
        "logistic_fit_seconds": classifier.fit_seconds_,
        "predict_seconds": predict_seconds,
        "train_predict_seconds": train_predict_seconds,
        "starting_rss_bytes": start_rss,
        "peak_rss_bytes_sampled": ram["peak_bytes"],
        "input_feature_count": 23,
        "output_feature_count": len(output_names),
        "output_feature_names": output_names,
        "lineage": {name: binning.lineage_[name] for name in output_names},
        "binning_diagnostics": binning.tables_,
        "selection_plan_hash": plan["plan_hash"] if plan else None,
        "selection_excluded": plan["excluded"] if plan else {},
        "coefficients": {
            "intercept": float(classifier.intercept_[0]),
            "by_feature": dict(
                zip(output_names, classifier.coef_[0].tolist(), strict=True)
            ),
        },
        "convergence": {
            "n_iter": int(classifier.n_iter_[0]),
            "max_iter": 1000,
            "warning": any(issubclass(w.category, ConvergenceWarning) for w in caught),
        },
        "estimator_params": classifier.get_params(deep=False),
        "fit_warnings": [
            {"category": warning.category.__name__, "message": str(warning.message)}
            for warning in caught
        ],
        "train_rows": len(y_train),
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


def run_p3_standard(root: Path, *, stage: str = "m03") -> dict:
    if stage not in {"m03", "m04"}:
        raise ValueError("Only one checkpoint stage at a time")
    root = root.resolve()
    config = load_compute_config(root / "configs/compute/local.yaml", root)
    profile = load_profile(root / "configs/compute/profiles.yaml", "STANDARD")
    if (config.environment, config.device, config.threads) != ("LOCAL", "cpu", 2):
        raise ValueError("M03/M04 STANDARD requires LOCAL CPU and two threads")
    if profile["logistic_max_iter"] != 1000:
        raise ValueError("STANDARD logistic max_iter differs")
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
    p3_config = load_p3_config(root / "configs/p3_binning.yaml", names)
    train_mart, validation_mart, hashes = _input_marts(root, "research", names, 42)
    train_hash = stable_hash(train_mart.case_id.tolist())
    validation_hash = stable_hash(validation_mart.case_id.tolist())
    train_week = train_mart["WEEK_NUM"].copy()
    validation_week = validation_mart["WEEK_NUM"].copy()
    x_train, y_train = _validate_mart(train_mart, names, 50, 71)
    x_validation, y_validation = _validate_mart(validation_mart, names, 72, 80)
    del train_mart, validation_mart
    reference = _reference_standard(
        root, names, hashes, train_hash, validation_hash, profile, 2
    )
    m03 = _model(names, p3_config, selected=False)
    if (
        m03.named_steps["classifier"].get_params(deep=False)
        != reference["estimator_params"]
    ):
        raise ValueError("M03 LogisticRegression differs from saved M01/M02")
    identity = {
        "environment": "LOCAL",
        "depth": "STANDARD",
        "dataset_mode": "research",
        "data_hashes": hashes,
        "source_hashes": {name: sha256_file(root / name) for name in SOURCE_PATHS},
        "git": git_context(root),
        "versions": package_versions(),
        "profile": profile,
        "seed": 42,
        "threads": 2,
        "feature_names": names,
        "p3_config": p3_config,
        "train_case_id_hash": train_hash,
        "validation_case_id_hash": validation_hash,
        "reference_standard": reference,
    }
    run_hash = stable_hash(identity)
    directory = root / "data/processed/p3_standard" / run_hash[:16]
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        if (
            json.loads(manifest_path.read_text(encoding="utf-8"))["run_hash"]
            != run_hash
        ):
            raise ValueError("Existing STANDARD run identity differs")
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
    if stage == "m03":
        status = _trial(
            directory,
            run_hash,
            "M03",
            m03,
            x_train,
            y_train,
            train_week,
            x_validation,
            y_validation,
            validation_week,
            None,
            None,
        )
        return {"run_directory": str(directory), "model_id": "M03", "status": status}
    if not _completed(directory, "M03", run_hash):
        raise ValueError("M03 STANDARD checkpoint must complete before M04")
    m03_result = json.loads((directory / "M03.json").read_text(encoding="utf-8"))
    fitted_m03 = joblib.load(directory / "M03.joblib")
    plan = _selection_plan(
        directory, run_hash, x_train, y_train, train_week, fitted_m03, m03_result
    )
    m04 = _model(names, p3_config, selected=True)
    status = _trial(
        directory,
        run_hash,
        "M04",
        m04,
        x_train,
        y_train,
        train_week,
        x_validation,
        y_validation,
        validation_week,
        plan,
        fitted_m03,
    )
    return {"run_directory": str(directory), "model_id": "M04", "status": status}
