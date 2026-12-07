"""One FAST experiment runner for local and optional Colab environments.

This is a resource benchmark, not model selection. Only Train and Validation are
read; Calibration and OOT are never used here.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd
import psutil
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .compute import (
    FINGERPRINT_PATHS,
    ComputeConfig,
    atomic_json,
    code_fingerprint,
    fingerprint_from_hashes,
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
from .mart_validation import SERVICE_FIELDS
from .temporal_marts import research_predictors

MODEL_IDS = ("M00", "M01", "M05", "M07")
BUNDLE_PREFIX = "credit-risk-colab-fast/"


def _verified_archive_fingerprint(archive_path: Path) -> str:
    """Verify every bundle member before deriving the run's source identity."""
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.namelist()
        if len(members) != len(set(members)):
            raise ValueError("Duplicate source archive member")
        manifest_name = BUNDLE_PREFIX + "BUNDLE_MANIFEST.json"
        if manifest_name not in members:
            raise ValueError("Missing source bundle manifest")
        bundle = json.loads(archive.read(manifest_name))
        hashes = bundle.get("files")
        if (
            not isinstance(hashes, dict)
            or not set(FINGERPRINT_PATHS).issubset(hashes)
            or any(
                not isinstance(name, str)
                or not name
                or name.startswith("/")
                or name.endswith("/")
                or ".." in Path(name).parts
                or not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
                for name, digest in hashes.items()
            )
            or set(members)
            != {manifest_name} | {BUNDLE_PREFIX + name for name in hashes}
        ):
            raise ValueError("Invalid source bundle manifest or members")
        for name, digest in hashes.items():
            if hashlib.sha256(archive.read(BUNDLE_PREFIX + name)).hexdigest() != digest:
                raise ValueError(f"Source bundle file hash differs: {name}")
        return fingerprint_from_hashes(hashes)


class NativeNumericModel:
    """Keep native tree estimator, numeric conversion and column order together."""

    def __init__(
        self,
        model_id: str,
        feature_names: list[str],
        *,
        device: str,
        threads: int,
        trees: int,
        depth: int,
        early_stopping_rounds: int,
        seed: int,
    ) -> None:
        self.model_id = model_id
        self.feature_names = list(feature_names)
        self.device = device
        self.threads = threads
        self.trees = trees
        self.depth = depth
        self.early_stopping_rounds = early_stopping_rounds
        self.seed = seed
        self.model = None

    def _numeric(self, x: pd.DataFrame) -> pd.DataFrame:
        if x.columns.tolist() != self.feature_names:
            raise ValueError("Native model input schema or column order differs")
        return x.astype("float32")

    def fit(
        self,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_validation: pd.DataFrame,
        y_validation: pd.Series,
    ) -> NativeNumericModel:
        train = self._numeric(x_train)
        validation = self._numeric(x_validation)
        if self.model_id == "M05":
            from catboost import CatBoostClassifier

            self.model = CatBoostClassifier(
                iterations=self.trees,
                depth=self.depth,
                learning_rate=0.05,
                loss_function="Logloss",
                eval_metric="AUC",
                random_seed=self.seed,
                thread_count=self.threads,
                task_type="GPU" if self.device == "gpu" else "CPU",
                devices="0" if self.device == "gpu" else None,
                allow_writing_files=False,
                verbose=False,
            )
            self.model.fit(
                train,
                y_train,
                eval_set=(validation, y_validation),
                early_stopping_rounds=self.early_stopping_rounds,
                use_best_model=True,
            )
        elif self.model_id == "M07":
            from xgboost import XGBClassifier

            self.model = XGBClassifier(
                n_estimators=self.trees,
                max_depth=self.depth,
                learning_rate=0.05,
                tree_method="hist",
                device="cuda" if self.device == "gpu" else "cpu",
                n_jobs=self.threads,
                random_state=self.seed,
                eval_metric="logloss",
                early_stopping_rounds=self.early_stopping_rounds,
            )
            self.model.fit(
                train, y_train, eval_set=[(validation, y_validation)], verbose=False
            )
        else:
            raise ValueError("NativeNumericModel supports M05 and M07")
        return self

    def predict_proba(self, x: pd.DataFrame):
        if self.model is None:
            raise RuntimeError("Native model is not fitted")
        return self.model.predict_proba(self._numeric(x))


def _synthetic_marts(
    names: list[str], seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Built-in deterministic fixture; no real records or remote downloads."""
    generator = random.Random(seed)
    rows = []
    canonical = hashlib.sha256()
    for week, size in [(w, 900) for w in range(50, 72)] + [
        (w, 180) for w in range(72, 81)
    ]:
        decision_date = date(2019, 12, 17) + timedelta(days=(week - 50) * 7)
        for _ in range(size):
            case_id = len(rows) + 1
            values = [round(generator.random() * 10, 6) for _ in range(19)]
            values[6] = round(generator.random() * 100000, 2)
            if generator.random() < 0.2:
                values[1] = None
            if generator.random() < 0.3:
                values[9] = None
            elif generator.random() < 0.08:
                values[9] = -1.0
            derived = [
                int(values[1] is None),
                int(values[9] is None),
                None if values[9] is None else int(values[9] == -1),
                math.log1p(values[6]),
            ]
            probability = 0.025 + 0.035 * (values[0] > 6) + 0.02 * (values[1] is None)
            target = int(generator.random() < probability)
            row = dict(zip(names, values + derived, strict=True))
            row.update(
                case_id=case_id,
                date_decision=decision_date.isoformat(),
                MONTH=decision_date.strftime("%Y-%m"),
                WEEK_NUM=week,
                target=target,
            )
            rows.append(row)
            canonical.update(
                (str((week, case_id, tuple(values), target)) + "\n").encode()
            )
    mart = pd.DataFrame(rows, columns=SERVICE_FIELDS + names)
    return (
        mart.loc[mart.WEEK_NUM.between(50, 71)].copy(),
        mart.loc[mart.WEEK_NUM.between(72, 80)].copy(),
        canonical.hexdigest(),
    )


def _validate_mart(
    mart: pd.DataFrame, names: list[str], first: int, last: int
) -> tuple[pd.DataFrame, pd.Series]:
    if mart.columns.tolist() != SERVICE_FIELDS + names:
        raise ValueError("Research mart must match the 23-feature whitelist")
    if (
        mart.empty
        or mart.case_id.isna().any()
        or not mart.case_id.is_unique
        or mart["WEEK_NUM"].isna().any()
        or not mart.WEEK_NUM.between(first, last).all()
        or mart.target.isna().any()
        or not mart.target.isin([0, 1]).all()
    ):
        raise ValueError("Research mart violates key, target or temporal rules")
    if any(not pd.api.types.is_numeric_dtype(mart[name]) for name in names):
        raise ValueError("All approved predictors must be numeric")
    return mart[names].copy(), mart.target.copy()


def _sample_train(mart: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    if not 0 < fraction <= 0.10:
        raise ValueError("FAST train fraction must be in (0, 0.10]")
    parts = []
    for _, group in mart.groupby(["WEEK_NUM", "target"], sort=True):
        count = max(1, round(len(group) * fraction))
        parts.append(group.sample(n=count, random_state=seed))
    return pd.concat(parts).sort_values(["WEEK_NUM", "case_id"]).reset_index(drop=True)


def _model(
    model_id: str, names: list[str], config: ComputeConfig, profile: dict, seed: int
):
    if model_id == "M00":
        return DummyClassifier(strategy="prior")
    if model_id == "M01":
        numeric = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]
        )
        preprocessing = ColumnTransformer(
            [("numeric", numeric, names)], verbose_feature_names_out=False
        )
        return Pipeline(
            [
                ("preprocess", preprocessing),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=profile["logistic_max_iter"],
                        random_state=seed,
                        class_weight=None,
                    ),
                ),
            ]
        )
    return NativeNumericModel(
        model_id,
        names,
        device=config.device,
        threads=config.threads,
        trees=profile["max_trees"],
        depth=profile["max_depth"],
        early_stopping_rounds=profile["early_stopping_rounds"],
        seed=seed,
    )


def _run_trial(
    model_id: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
    names: list[str],
    config: ComputeConfig,
    profile: dict,
    seed: int,
    run_directory: Path,
    run_hash: str,
) -> dict:
    trial_hash = stable_hash({"run_hash": run_hash, "model_id": model_id})
    result_path = run_directory / f"{model_id}.json"
    model_path = run_directory / f"{model_id}.joblib"
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if (
            result.get("complete") is True
            and result.get("trial_hash") == trial_hash
            and model_path.exists()
            and result.get("model_sha256") == sha256_file(model_path)
        ):
            return {
                "model_id": model_id,
                "status": "resumed",
                "result_path": str(result_path),
            }

    model = _model(model_id, names, config, profile, seed)
    starting_rss = psutil.Process().memory_info().rss
    with threadpool_limits(limits=config.threads), sampled_peak_rss() as ram:
        started = time.perf_counter()
        if isinstance(model, NativeNumericModel):
            model.fit(x_train, y_train, x_validation, y_validation)
        else:
            model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        probabilities = model.predict_proba(x_validation)[:, 1]
        predict_seconds = time.perf_counter() - started
        temporary_model = run_directory / f"{model_id}.joblib.tmp"
        joblib.dump(model, temporary_model, compress=3)
        loaded = joblib.load(temporary_model)
        reloaded_probabilities = loaded.predict_proba(x_validation.head(10))[:, 1]
        if not all(
            abs(a - b) <= 1e-10
            for a, b in zip(probabilities[:10], reloaded_probabilities)
        ):
            raise ValueError("Saved model does not reproduce probabilities")
    temporary_model.replace(model_path)
    result = {
        "complete": True,
        "trial_hash": trial_hash,
        "model_id": model_id,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "peak_rss_bytes_sampled": ram["peak_bytes"],
        "starting_rss_bytes": starting_rss,
        "model_bytes": model_path.stat().st_size,
        "model_sha256": sha256_file(model_path),
        "validation_auc_fast_only": roc_auc_score(y_validation, probabilities),
        "validation_brier_fast_only": brier_score_loss(y_validation, probabilities),
        "train_rows": len(x_train),
        "validation_rows": len(x_validation),
        "threads": config.threads,
        "device": config.device,
    }
    atomic_json(result_path, result)
    return {
        "model_id": model_id,
        "status": "completed",
        "result_path": str(result_path),
    }


def run_fast_benchmark(
    project_root: Path,
    config_path: Path,
    *,
    dataset_mode: str = "synthetic",
    seed: int = 42,
    model_ids: tuple[str, ...] | None = None,
    cloud_data_authorized: bool = False,
    source_commit_sha: str | None = None,
    source_archive_sha256: str | None = None,
) -> dict:
    """Run or resume separate FAST trials; no tuning or Calibration/OOT access."""
    project_root = project_root.resolve()
    config = load_compute_config(config_path, project_root)
    profile = load_profile(project_root / "configs/compute/profiles.yaml", "FAST")
    if dataset_mode not in {"synthetic", "research"}:
        raise ValueError("Unknown dataset mode")
    if (
        dataset_mode == "research"
        and config.environment != "LOCAL"
        and not cloud_data_authorized
    ):
        raise PermissionError("Cloud research data use needs separate owner approval")
    selected = model_ids or (("M05", "M07") if config.device == "gpu" else MODEL_IDS)
    if (
        not selected
        or len(selected) != len(set(selected))
        or any(model_id not in MODEL_IDS for model_id in selected)
    ):
        raise ValueError("Unsupported FAST model ID")
    hardware = hardware_snapshot(project_root)
    if hardware["ram_available_bytes"] < profile["min_available_gib"] * 1024**3:
        raise RuntimeError("Insufficient available RAM for FAST preflight")
    if config.device == "gpu" and not hardware["gpu"]["nvidia"]:
        raise RuntimeError("COLAB_GPU requires a visible NVIDIA GPU")
    if hardware["disk_free_bytes"] < 1024**3:
        raise RuntimeError("Less than 1 GiB disk available for artifacts")
    if config.environment == "LOCAL" and config.device != "cpu":
        raise ValueError("Local benchmark is CPU only")
    limit_threads(config.threads)
    git = git_context(project_root)
    if source_commit_sha is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", source_commit_sha):
            raise ValueError("source_commit_sha must be a full Git SHA")
        if git["commit_sha"] is not None and git["commit_sha"] != source_commit_sha:
            raise ValueError("Provided SHA differs from checked-out Git HEAD")
        git["commit_sha"] = source_commit_sha
    if source_archive_sha256 is not None and not re.fullmatch(
        r"[0-9a-f]{64}", source_archive_sha256
    ):
        raise ValueError("source_archive_sha256 must be a SHA-256 hex digest")
    if (
        config.environment != "LOCAL"
        and git["commit_sha"] is None
        and source_archive_sha256 is None
    ):
        raise ValueError("Colab needs an identified source commit or archive")
    names = research_predictors(project_root)
    if dataset_mode == "synthetic":
        train_mart, validation_mart, dataset_hash = _synthetic_marts(names, seed)
        dataset_hashes = {"synthetic_generator": dataset_hash}
    else:
        train_path = config.data_root / "feature_mart_train.parquet"
        validation_path = config.data_root / "feature_mart_validation.parquet"
        dataset_hashes = {
            "train_mart": sha256_file(train_path),
            "validation_mart": sha256_file(validation_path),
        }
        train_mart = pd.read_parquet(train_path)
        validation_mart = pd.read_parquet(validation_path)
        if len(train_mart) != 310689 or len(validation_mart) != 80614:
            raise ValueError("Research mart row counts differ from approved split")
    x_validation, y_validation = _validate_mart(validation_mart, names, 72, 80)
    _validate_mart(train_mart, names, 50, 71)
    train_sample = _sample_train(train_mart, profile["train_fraction"], seed)
    x_train, y_train = _validate_mart(train_sample, names, 50, 71)
    if y_train.nunique() != 2 or y_validation.nunique() != 2:
        raise ValueError("Both target classes are required for FAST metrics")
    identity = {
        "environment": config.environment,
        "device": config.device,
        "depth": "FAST",
        "threads": config.threads,
        "profile": profile,
        "seed": seed,
        "dataset_mode": dataset_mode,
        "dataset_hashes": dataset_hashes,
        "code_fingerprint": code_fingerprint(project_root),
        "source_archive_sha256": source_archive_sha256,
        "git": git,
        "versions": package_versions(),
        "feature_names": names,
    }
    run_hash = stable_hash(identity)
    run_directory = config.artifact_root / run_hash[:16]
    run_directory.mkdir(parents=True, exist_ok=True)
    manifest_path = run_directory / "manifest.json"
    manifest = {
        **identity,
        "run_hash": run_hash,
        "hardware_at_start": hardware,
        "train_sample_rows": len(train_sample),
        "validation_rows": len(validation_mart),
        "peak_rss_method": (
            "50 ms RSS sampling; children included when permissions allow; "
            "short spikes may be missed"
        ),
    }
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("run_hash") != run_hash:
            raise ValueError("Existing run manifest identity differs")
    else:
        atomic_json(manifest_path, manifest)
    trials = []
    for model_id in selected:
        try:
            trial = _run_trial(
                model_id,
                x_train,
                y_train,
                x_validation,
                y_validation,
                names,
                config,
                profile,
                seed,
                run_directory,
                run_hash,
            )
        except Exception as error:
            trial = {
                "model_id": model_id,
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error)[:500],
            }
            atomic_json(run_directory / f"{model_id}.error.json", trial)
        trials.append(trial)
    return {"run_directory": str(run_directory), "trials": trials}


def verify_returned_cloud_run(
    directory: Path, project_root: Path, archive_path: Path | None = None
) -> dict:
    """Check a manually returned synthetic Colab run without loading pickles."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    commit_sha = manifest.get("git", {}).get("commit_sha")
    archive_sha = manifest.get("source_archive_sha256")
    if (
        manifest.get("environment") not in {"COLAB_CPU", "COLAB_GPU"}
        or manifest.get("dataset_mode") != "synthetic"
        or not (
            (isinstance(commit_sha, str) and re.fullmatch(r"[0-9a-f]{40}", commit_sha))
            or (
                isinstance(archive_sha, str)
                and re.fullmatch(r"[0-9a-f]{64}", archive_sha)
            )
        )
    ):
        raise ValueError("Returned run is not an identified synthetic Colab run")
    if archive_sha is not None:
        if archive_path is None or sha256_file(archive_path) != archive_sha:
            raise ValueError("Original source archive SHA-256 differs or is missing")
        expected_fingerprint = _verified_archive_fingerprint(archive_path)
    else:
        expected_fingerprint = code_fingerprint(project_root)
    names = research_predictors(project_root)
    if manifest.get("feature_names") != names:
        raise ValueError("Returned feature whitelist differs")
    if manifest.get("code_fingerprint") != expected_fingerprint:
        raise ValueError("Returned code fingerprint differs from verified source")
    _, _, expected_hash = _synthetic_marts(names, manifest["seed"])
    if manifest.get("dataset_hashes") != {"synthetic_generator": expected_hash}:
        raise ValueError("Synthetic dataset hash differs between environments")
    identity_keys = (
        "environment",
        "device",
        "depth",
        "threads",
        "profile",
        "seed",
        "dataset_mode",
        "dataset_hashes",
        "code_fingerprint",
        "source_archive_sha256",
        "git",
        "versions",
        "feature_names",
    )
    if (
        stable_hash({key: manifest[key] for key in identity_keys})
        != manifest["run_hash"]
    ):
        raise ValueError("Run identity hash differs from manifest")
    if directory.name != manifest["run_hash"][:16]:
        raise ValueError("Run directory does not match manifest hash")
    expected_models = ("M05", "M07") if manifest["device"] == "gpu" else MODEL_IDS
    verified = []
    for model_id in expected_models:
        result_path = directory / f"{model_id}.json"
        model_path = directory / f"{model_id}.joblib"
        if not result_path.exists() or not model_path.exists():
            raise ValueError(f"Missing completed trial: {model_id}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if (
            result.get("complete") is not True
            or result.get("model_id") != model_id
            or result.get("trial_hash")
            != stable_hash({"run_hash": manifest["run_hash"], "model_id": model_id})
            or result.get("model_sha256") != sha256_file(model_path)
        ):
            raise ValueError(f"Corrupt or incomplete trial: {model_id}")
        verified.append(model_id)
    return {
        "environment": manifest["environment"],
        "commit_sha": commit_sha,
        "source_archive_sha256": archive_sha,
        "synthetic_dataset_hash": expected_hash,
        "verified_trials": verified,
    }
