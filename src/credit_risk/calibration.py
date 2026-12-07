"""Frozen development calibration of saved research models."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import yaml
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .baselines import binary_smoke_metrics, weekly_binary_metrics
from .compute import atomic_json, package_versions, sha256_file, stable_hash
from .mart_validation import prepare_research_inputs
from .scorecard import score_samples, score_scale
from .temporal_marts import research_predictors

MODEL_PATHS = {
    "M04": "data/processed/p3_standard/0c9ece194f8f25e2",
    "M05": "data/processed/boosting_standard/d595ca03bc741033",
    "M07": "data/processed/boosting_standard/d595ca03bc741033",
}
SOURCE_PATHS = (
    "src/credit_risk/calibration.py",
    "src/credit_risk/baselines.py",
    "src/credit_risk/mart_validation.py",
    "src/credit_risk/scorecard.py",
    "src/credit_risk/benchmark.py",
    "scripts/run_calibration_standard.py",
)


def clipped(probability, eps: float) -> np.ndarray:
    values = np.asarray(probability, dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Raw probabilities must be finite and in [0, 1]")
    return np.clip(values, eps, 1 - eps)


def select_method(
    losses: dict[str, float], threshold: float, preference: list[str]
) -> str:
    if (
        set(losses) != set(preference)
        or threshold < 0
        or not all(np.isfinite(list(losses.values())))
    ):
        raise ValueError("Invalid method losses or selection rule")
    best = min(losses.values())
    return next(name for name in preference if losses[name] <= best + threshold)


class CalibratedModel:
    """Saved base estimator plus the selected, separately fitted calibration map."""

    def __init__(self, base_model, calibrator, method: str, eps: float, feature_names):
        self.base_model = base_model
        self.calibrator = calibrator
        self.method = method
        self.eps = eps
        self.feature_names = list(feature_names)

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        if x.columns.tolist() != self.feature_names:
            raise ValueError("Calibrated model input schema or order differs")
        raw = clipped(self.base_model.predict_proba(x)[:, 1], self.eps)
        if self.method == "raw":
            pd_bad = raw
        elif self.method == "platt":
            pd_bad = self.calibrator.predict_proba(logit(raw).reshape(-1, 1))[:, 1]
        elif self.method == "isotonic":
            pd_bad = self.calibrator.predict(raw)
        else:
            raise ValueError("Unknown calibration method")
        bad = clipped(pd_bad, self.eps)
        return np.column_stack((1 - bad, bad))


def reliability(y, p, edges: list[float]) -> list[dict]:
    labels = np.asarray(y)
    probabilities = np.asarray(p)
    bin_id = np.clip(
        np.searchsorted(edges, probabilities, side="right") - 1, 0, len(edges) - 2
    )
    return [
        {
            "lower": float(edges[i]),
            "upper": float(edges[i + 1]),
            "count": int((bin_id == i).sum()),
            "bad_count": int(labels[bin_id == i].sum()),
            "observed_br": float(labels[bin_id == i].mean())
            if (bin_id == i).any()
            else None,
            "mean_pd": float(probabilities[bin_id == i].mean())
            if (bin_id == i).any()
            else None,
        }
        for i in range(len(edges) - 1)
    ]


def calibration_line(y, p, eps: float) -> dict:
    diagnostic = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    diagnostic.fit(logit(clipped(p, eps)).reshape(-1, 1), np.asarray(y))
    return {
        "intercept": float(diagnostic.intercept_[0]),
        "slope": float(diagnostic.coef_[0, 0]),
    }


def _base_model(root: Path, model_id: str, names: list[str]):
    directory = root / MODEL_PATHS[model_id]
    metadata = json.loads((directory / f"{model_id}.json").read_text())
    manifest = json.loads((directory / "manifest.json").read_text())
    path = directory / f"{model_id}.joblib"
    if (
        not metadata.get("complete")
        or metadata.get("model_id") != model_id
        or metadata["model_sha256"] != sha256_file(path)
        or metadata["run_hash"] != manifest["run_hash"]
        or manifest["feature_names"] != names
    ):
        raise ValueError(f"Saved {model_id} identity or feature schema differs")
    return joblib.load(path), {
        "path": str(path.relative_to(root)),
        "sha256": metadata["model_sha256"],
        "run_hash": metadata["run_hash"],
    }


def _complete(directory: Path, model_id: str, run_hash: str) -> dict | None:
    path = directory / f"{model_id}.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    if result.get("run_hash") != run_hash or not result.get("complete"):
        raise ValueError("Existing calibration checkpoint has different identity")
    if any(
        sha256_file(directory / name) != digest
        for name, digest in result["artifact_sha256"].items()
    ):
        raise ValueError("Existing calibration checkpoint artifact hash differs")
    return result


def run_calibration(root: Path, model_id: str) -> dict:
    root = root.resolve()
    if model_id not in MODEL_PATHS:
        raise ValueError("Only frozen M04, M05 and M07 are eligible")
    if psutil.virtual_memory().available < 4 * 2**30:
        raise RuntimeError("Available RAM below 4 GiB")
    config_path = root / "configs/calibration_standard.yaml"
    config = yaml.safe_load(config_path.read_text())
    if config["fit_weeks"] != [81, 82, 83] or config["selection_weeks"] != [84, 85]:
        raise ValueError("Approved calibration partition differs")
    eps = float(config["probability_clip_eps"])
    if not 0 < eps < 0.01:
        raise ValueError("Invalid probability clipping")
    names = research_predictors(root)
    base, base_identity = _base_model(root, model_id, names)
    data_root = root / "data/processed"
    data_path = data_root / "feature_mart_calibration.parquet"
    input_hashes = {
        "mart": sha256_file(data_path),
        "registry": sha256_file(data_root / "04_feature_registry.csv"),
        "derived_spec": sha256_file(data_root / "04_derived_feature_spec.csv"),
        "whitelist": sha256_file(root / "configs/research_features.yaml"),
        "config": sha256_file(config_path),
    }
    identity = {
        "config": config,
        "input_sha256": input_hashes,
        "base": base_identity,
        "feature_names": names,
    }
    run_hash = stable_hash(identity)[:16]
    directory = data_root / "calibration_standard" / run_hash
    directory.mkdir(parents=True, exist_ok=True)
    source_hashes = {name: sha256_file(root / name) for name in SOURCE_PATHS}
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if (
            existing["run_hash"] != run_hash
            or existing.get("source_sha256", source_hashes) != source_hashes
        ):
            raise ValueError("Calibration provenance differs")
        result_path = directory / f"{model_id}.json"
        if existing.get("result_sha256") and existing["result_sha256"] != sha256_file(
            result_path
        ):
            raise ValueError("Calibration result hash differs")
    manifest = {
        **identity,
        "run_hash": run_hash,
        "versions": package_versions(),
        "source_sha256": source_hashes,
    }
    result_path = directory / f"{model_id}.json"
    if result_path.exists():
        manifest["result_sha256"] = sha256_file(result_path)
    atomic_json(manifest_path, manifest)
    prior = _complete(directory, model_id, run_hash)
    if prior is not None:
        return prior
    mart = pd.read_parquet(data_path)
    x, y, metadata = prepare_research_inputs(
        mart,
        names,
        pd.read_csv(data_root / "04_feature_registry.csv"),
        pd.read_csv(data_root / "04_derived_feature_spec.csv"),
        first_week=81,
        last_week=85,
        expected_rows=config["expected_rows"],
    )
    fit_mask = metadata.WEEK_NUM.isin(config["fit_weeks"]).to_numpy()
    selection_mask = metadata.WEEK_NUM.isin(config["selection_weeks"]).to_numpy()
    if not np.all(fit_mask | selection_mask) or np.any(fit_mask & selection_mask):
        raise ValueError("Calibration partition does not cover approved weeks")
    counts = {}
    for label, mask in (("fit", fit_mask), ("selection", selection_mask)):
        bad = int(y.to_numpy()[mask].sum())
        good = int(mask.sum()) - bad
        counts[label] = {"rows": int(mask.sum()), "bad": bad, "good": good}
        if min(good, bad) < config["minimum_class_count_per_partition"]:
            raise RuntimeError(f"Insufficient classes in calibration {label}")
    with threadpool_limits(limits=2):
        start = time.perf_counter()
        raw_all = np.asarray(base.predict_proba(x)[:, 1], dtype=float)
        predict_seconds = time.perf_counter() - start
        raw = clipped(raw_all, eps)
        platt = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
        start = time.perf_counter()
        platt.fit(logit(raw[fit_mask]).reshape(-1, 1), y.to_numpy()[fit_mask])
        platt_seconds = time.perf_counter() - start
        isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        start = time.perf_counter()
        isotonic.fit(raw[fit_mask], y.to_numpy()[fit_mask])
        isotonic_seconds = time.perf_counter() - start
        probabilities = {
            "raw": raw,
            "platt": clipped(platt.predict_proba(logit(raw).reshape(-1, 1))[:, 1], eps),
            "isotonic": clipped(isotonic.predict(raw), eps),
        }
        labels = y.to_numpy()[selection_mask]
        comparison = {}
        for method, values in probabilities.items():
            selected_values = values[selection_mask]
            comparison[method] = {
                **binary_smoke_metrics(labels, selected_values),
                "calibration_line": calibration_line(labels, selected_values, eps),
                "reliability": reliability(
                    labels, selected_values, config["reliability_bin_edges"]
                ),
                "weekly": weekly_binary_metrics(
                    metadata.WEEK_NUM.to_numpy()[selection_mask],
                    labels,
                    selected_values,
                ),
                "unique_pd": int(np.unique(selected_values).size),
            }
    if float(platt.coef_[0, 0]) <= 0:
        raise ValueError("Platt fitted slope is non-positive; ranking changed")
    ordering = np.argsort(raw, kind="stable")
    if np.any(np.diff(probabilities["platt"][ordering]) < -1e-12) or np.any(
        np.diff(probabilities["isotonic"][ordering]) < -1e-12
    ):
        raise ValueError("Calibration mapping reversed ranking")
    losses = {method: value["log_loss"] for method, value in comparison.items()}
    chosen = select_method(
        losses, config["log_loss_equivalence_absolute"], config["method_preference"]
    )
    prediction = metadata[["case_id", "WEEK_NUM"]].copy()
    prediction["target"] = y.to_numpy()
    prediction["partition"] = np.where(fit_mask, "fit", "selection")
    for method, values in probabilities.items():
        prediction[f"{method}_pd"] = values
    prediction["selected_pd"] = probabilities[chosen]
    if model_id == "M04":
        factor, offset = score_scale()
        prediction["raw_score"] = score_samples(base, x, factor=factor, offset=offset)
    artifacts = {}
    for method, calibrator in (("platt", platt), ("isotonic", isotonic)):
        name = f"{model_id}.{method}.joblib"
        joblib.dump(calibrator, directory / name, compress=3)
        artifacts[name] = sha256_file(directory / name)
    name = f"{model_id}.bundle.joblib"
    bundle = CalibratedModel(
        base,
        None if chosen == "raw" else {"platt": platt, "isotonic": isotonic}[chosen],
        chosen,
        eps,
        names,
    )
    joblib.dump(bundle, directory / name, compress=3)
    artifacts[name] = sha256_file(directory / name)
    name = f"{model_id}.predictions.parquet"
    prediction.to_parquet(directory / name, index=False)
    artifacts[name] = sha256_file(directory / name)
    reloaded = joblib.load(directory / f"{model_id}.bundle.joblib")
    with threadpool_limits(limits=2):
        reloaded_pd = reloaded.predict_proba(x)[:, 1]
    max_error = float(np.max(np.abs(reloaded_pd - probabilities[chosen])))
    if max_error > 1e-12:
        raise ValueError("Reloaded calibrated bundle prediction differs")
    result = {
        "complete": True,
        "model_id": model_id,
        "run_hash": run_hash,
        "base": base_identity,
        "counts": counts,
        "chosen_method": chosen,
        "comparison": comparison,
        "platt_logit_slope": float(platt.coef_[0, 0]),
        "clip_count_raw": int((raw_all != raw).sum()),
        "fit_seconds": {"platt": platt_seconds, "isotonic": isotonic_seconds},
        "base_predict_seconds": predict_seconds,
        "reload_max_error": max_error,
        "artifact_sha256": artifacts,
        "artifact_bytes": {
            name: (directory / name).stat().st_size for name in artifacts
        },
        "selection_is_development_not_independent": True,
    }
    atomic_json(directory / f"{model_id}.json", result)
    manifest["result_sha256"] = sha256_file(directory / f"{model_id}.json")
    atomic_json(manifest_path, manifest)
    return result
