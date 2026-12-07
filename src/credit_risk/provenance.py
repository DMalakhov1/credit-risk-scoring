"""Read-only historical verification and fail-closed provenance for new runs.

Historical v1.0 checks describe evidence available *after* OOT was opened. They
are not retroactive proof that every strict check ran before that opening.
"""

from __future__ import annotations

import json
import math
import platform
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

import joblib
import pandas as pd
import pyarrow.parquet as pq

from .compute import package_versions, sha256_file, stable_hash
from .development_freeze import CALIBRATION_RUNS
from .mart_validation import SERVICE_FIELDS
from .oot_validation import FREEZE_ID, FREEZE_RUN, MODEL_PATHS, verify_frozen_inputs
from .scorecard import score_scale

HISTORICAL_OOT_RUN = "4c8b46e11d16b596"
HISTORICAL_P3_RUN = "0c9ece194f8f25e2"


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path.name}")
    return value


def _matching_hash(path: Path, expected: str, label: str) -> None:
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f"Missing SHA-256 claim: {label}")
    if not path.is_file() or sha256_file(path) != expected:
        raise ValueError(f"Provenance hash differs: {label}")


def _historical_auxiliaries(root: Path, freeze: dict) -> dict:
    """Check every input used by reports against saved cross-artifact links."""
    data = root / "data/processed"
    p3 = data / "p3_standard" / HISTORICAL_P3_RUN
    p3_manifest = _read_json(p3 / "manifest.json")
    m03 = _read_json(p3 / "M03.json")
    m04 = _read_json(p3 / "M04.json")
    plan = _read_json(p3 / "selection_plan.json")
    scorecard = _read_json(p3 / "M04.scorecard.json")
    if (
        p3_manifest["run_hash"] != m03["run_hash"]
        or m03["run_hash"] != m04["run_hash"]
        or plan["run_hash"] != m04["run_hash"]
        or plan["plan_hash"]
        != stable_hash(
            {key: value for key, value in plan.items() if key != "plan_hash"}
        )
        or plan["m03_model_sha256"] != m03["model_sha256"]
        or m04["selection_plan_hash"] != plan["plan_hash"]
        or plan["selected_names"] != m04["output_feature_names"]
        or scorecard["selected_feature_names"] != plan["selected_names"]
        or scorecard["lineage"] != m04["lineage"]
        or scorecard["run_hash"] != m04["run_hash"]
        or p3_manifest["feature_names"] != freeze["input_schema"]
        or scorecard["model_sha256"] != m04["model_sha256"]
        or scorecard["model_sha256"]
        != freeze["models_and_calibrators"]["M04"]["base_sha256"]
    ):
        raise ValueError("Historical selection or scorecard lineage differs")
    _matching_hash(p3 / "M03.joblib", m03["model_sha256"], "M03 model")
    _matching_hash(p3 / "M04.joblib", m04["model_sha256"], "M04 model")
    for model in ("M04", "M05", "M07"):
        cal = _read_json(
            data / "calibration_standard" / CALIBRATION_RUNS[model] / "manifest.json"
        )
        for key, name in (
            ("registry", "04_feature_registry.csv"),
            ("derived_spec", "04_derived_feature_spec.csv"),
        ):
            _matching_hash(data / name, cal["input_sha256"][key], f"{model} {key}")
        if (
            cal["feature_names"] != freeze["input_schema"]
            or cal["base"]["sha256"]
            != freeze["models_and_calibrators"][model]["base_sha256"]
        ):
            raise ValueError(f"Historical calibration input linkage differs: {model}")
    if (
        scorecard["source_code_sha256"]
        != _read_json(
            data / "calibration_standard" / CALIBRATION_RUNS["M04"] / "manifest.json"
        )["source_sha256"]["src/credit_risk/scorecard.py"]
    ):
        raise ValueError("Historical scorecard source linkage differs")
    # The scorecard JSON has no original standalone SHA. Reconstruct the fields
    # consumed by reporting from the saved model diagnostics without unpickling.
    factor = float(scorecard["factor"])
    offset = float(scorecard["offset"])
    expected_factor, expected_offset = score_scale()
    if (
        scorecard["base_score"] != 600
        or scorecard["base_good_bad_odds"] != 20
        or scorecard["pdo"] != 50
        or not math.isclose(factor, expected_factor, rel_tol=0, abs_tol=1e-12)
        or not math.isclose(offset, expected_offset, rel_tol=0, abs_tol=1e-12)
    ):
        raise ValueError("Historical scorecard scale differs")
    intercept = float(m04["coefficients"]["intercept"])
    if not math.isclose(
        float(scorecard["base_points"]), offset - factor * intercept, abs_tol=1e-10
    ):
        raise ValueError("Historical scorecard base points differ")
    if set(scorecard["bin_points"]) != {
        name.removeprefix("woe__") for name in plan["selected_names"]
    }:
        raise ValueError("Historical scorecard factors differ")
    for name in plan["selected_names"]:
        source = name.removeprefix("woe__")
        coefficient = float(m04["coefficients"]["by_feature"][name])
        original = m04["binning_diagnostics"][source]["rows"]
        saved = scorecard["bin_points"][source]
        if len(original) != len(saved):
            raise ValueError(f"Historical scorecard bins differ: {source}")
        for row, points in zip(original, saved, strict=True):
            if (
                points["bin"] != row["bin"]
                or points["count_train"] != row["count"]
                or points["lower_bound"] != row["lower_bound"]
                or points["upper_bound"] != row["upper_bound"]
                or points["woe"] != row["woe"]
                or not math.isclose(
                    float(points["points"]),
                    -factor * coefficient * float(row["woe"]),
                    rel_tol=0,
                    abs_tol=1e-10,
                )
            ):
                raise ValueError(f"Historical scorecard points differ: {source}")
    return {
        "selection_plan_hash": plan["plan_hash"],
        "scorecard_model_sha256": scorecard["model_sha256"],
    }


def verify_historical_v1(root: Path) -> dict:
    """Verify saved v1.0 release and report inputs; disclose source drift."""
    root = root.resolve()
    freeze = verify_frozen_inputs(root)
    versions = package_versions()
    if freeze["versions"] != versions:
        raise ValueError("Historical dependency versions differ")
    oot_dir = root / "data/processed/oot_validation" / HISTORICAL_OOT_RUN
    oot = _read_json(oot_dir / "manifest.json")
    _matching_hash(
        root
        / "data/processed/development_freeze"
        / FREEZE_RUN
        / "freeze_manifest.json",
        oot["freeze_manifest_sha256"],
        "freeze to OOT",
    )
    if (
        freeze["freeze_id"] != FREEZE_ID
        or oot["freeze_id"] != FREEZE_ID
        or oot["run_hash"] != HISTORICAL_OOT_RUN
        or oot["complete"] is not True
    ):
        raise ValueError("Historical OOT identity differs")
    for name, digest in oot["artifact_sha256"].items():
        _matching_hash(oot_dir / name, digest, f"OOT {name}")
    _matching_hash(
        root / "data/processed/oot_mart_metadata.json",
        oot["oot_mart_metadata_sha256"],
        "OOT mart metadata",
    )
    _matching_hash(
        root / "data/processed/feature_mart_oot.parquet",
        oot["oot_mart_sha256"],
        "OOT mart",
    )
    aux = _historical_auxiliaries(root, freeze)
    source_drift = {}
    calibration_drift = {}
    for model in ("M04", "M05", "M07"):
        base = _read_json(root / MODEL_PATHS[model] / "manifest.json")
        if base["versions"] != versions:
            raise ValueError(f"Historical base dependencies differ: {model}")
        source_drift[model] = sorted(
            name
            for name, digest in base["source_hashes"].items()
            if (root / name).is_file() and sha256_file(root / name) != digest
        )
        calibration = _read_json(
            root
            / "data/processed/calibration_standard"
            / CALIBRATION_RUNS[model]
            / "manifest.json"
        )
        if calibration["versions"] != versions:
            raise ValueError(f"Historical calibration dependencies differ: {model}")
        calibration_drift[model] = sorted(
            name
            for name, digest in calibration["source_sha256"].items()
            if (root / name).is_file() and sha256_file(root / name) != digest
        )
    oot_drift = sorted(
        name
        for name, digest in oot["source_sha256"].items()
        if (root / name).is_file() and sha256_file(root / name) != digest
    )
    known_base_drift = {"pyproject.toml", "src/credit_risk/temporal_marts.py"}
    if (
        any(set(paths) - known_base_drift for paths in source_drift.values())
        or any(calibration_drift.values())
        or oot_drift
    ):
        raise ValueError("Historical executable source drift exceeds known v1.0 gaps")
    return {
        "mode": "historical_v1_post_oot_read_only",
        "freeze": freeze,
        "oot": oot,
        "auxiliary_links": aux,
        "base_source_drift": source_drift,
        "calibration_source_drift": calibration_drift,
        "oot_source_drift": oot_drift,
        "limitation": "This verification was added after the original OOT opening.",
    }


def _inside(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("Strict provenance needs a relative path")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Strict provenance path escapes project root")
    return path


def _claim_file(root: Path, claim: dict, label: str) -> Path:
    if not isinstance(claim, dict):
        raise ValueError(f"Missing strict claim: {label}")
    path = _inside(root, claim["path"])
    _matching_hash(path, claim["sha256"], label)
    return path


def _period_frame(
    path: Path, names: list[str], claim: dict, label: str
) -> pd.DataFrame:
    if pq.read_schema(path).names != SERVICE_FIELDS + names:
        raise ValueError(f"Strict input schema/order differs: {label}")
    frame = pd.read_parquet(path, columns=["case_id", "WEEK_NUM", "target"])
    first, last = claim["weeks"]
    if (
        len(frame) != claim["rows"]
        or not len(frame)
        or frame.case_id.isna().any()
        or not frame.case_id.is_unique
        or not frame.WEEK_NUM.between(first, last).all()
        or frame.target.isna().any()
        or not frame.target.isin([0, 1]).all()
    ):
        raise ValueError(f"Strict dataset/split identity differs: {label}")
    return frame


@dataclass(frozen=True)
class StrictPreflight:
    """Capability returned only after non-evaluation dependencies pass checks."""

    root: Path
    manifest_path: Path
    trusted_sha256: str
    claims: dict
    development_ids: frozenset

    def _recheck_dependencies(self) -> None:
        _matching_hash(self.manifest_path, self.trusted_sha256, "strict manifest")
        for section in ("source_sha256", "config_sha256"):
            for name, digest in self.claims[section].items():
                _matching_hash(_inside(self.root, name), digest, f"{section}:{name}")
        for period in ("train", "validation", "calibration"):
            _claim_file(self.root, self.claims["datasets"][period], period)
        for label in (
            "split",
            "feature_registry",
            "reference_bins",
            "policies",
            "selection",
            "scorecard",
        ):
            _claim_file(self.root, self.claims[label], label)
        for model_id, model in self.claims["model_bundles"].items():
            for label in ("model", "calibrator", "bundle"):
                _claim_file(self.root, model[label], f"{model_id} {label}")

    def load_bundle(self, model_id: str):
        """Recheck bytes and executable dependencies before local deserialization."""
        self._recheck_dependencies()
        model = self.claims["model_bundles"][model_id]
        bundle = joblib.load(_inside(self.root, model["bundle"]["path"]))
        if list(getattr(bundle, "feature_names", [])) != self.claims["input_schema"]:
            raise ValueError("Loaded bundle input schema/order differs")
        base = getattr(bundle, "base_model", None)
        if hasattr(base, "named_steps"):
            base = base.named_steps.get("classifier")
        elif hasattr(base, "model"):
            base = base.model
        if list(getattr(base, "classes_", [])) != [0, 1]:
            raise ValueError("Bad-class probability mapping is not [0, 1]")
        return bundle

    def read_evaluation(self) -> pd.DataFrame:
        """Open protected rows only after preflight; verify bytes and row identity."""
        self._recheck_dependencies()
        claim = self.claims["evaluation"]
        path = _claim_file(self.root, claim, "evaluation")
        checked = _period_frame(path, self.claims["input_schema"], claim, "evaluation")
        if self.development_ids.intersection(checked.case_id):
            raise ValueError("Evaluation case_id overlaps development")
        return pd.read_parquet(path)


def verify_strict_preflight(
    root: Path, manifest_path: Path, *, trusted_sha256: str
) -> StrictPreflight:
    """Fail closed before evaluation rows or unchecked joblib are opened.

    The trusted SHA must come from an approved external run identity. A manifest
    cannot authenticate itself. This contract is for future runs only.
    """
    root = root.resolve()
    manifest_path = manifest_path.resolve()
    if not manifest_path.is_relative_to(root):
        raise ValueError("Strict manifest must be inside project root")
    _matching_hash(manifest_path, trusted_sha256, "strict manifest")
    claims = _read_json(manifest_path)
    required = {
        "schema_version",
        "source_sha256",
        "config_sha256",
        "environment",
        "input_schema",
        "split",
        "calibration_partition",
        "datasets",
        "evaluation",
        "feature_registry",
        "reference_bins",
        "policies",
        "selection",
        "scorecard",
        "model_bundles",
    }
    if (
        claims.get("schema_version") != "strict-1"
        or not required.issubset(claims)
        or not claims["source_sha256"]
        or not claims["config_sha256"]
        or not claims["model_bundles"]
    ):
        raise ValueError("Incomplete strict provenance claims")
    names = claims["input_schema"]
    if not isinstance(names, list) or not names or len(names) != len(set(names)):
        raise ValueError("Strict input schema is missing or ambiguous")
    for section in ("source_sha256", "config_sha256"):
        for name, digest in claims[section].items():
            _matching_hash(_inside(root, name), digest, f"{section}:{name}")
    environment = claims["environment"]
    required_packages = {"numpy", "pandas", "scikit-learn", "joblib"}
    if "M04" in claims["model_bundles"]:
        required_packages.add("optbinning")
    if "M05" in claims["model_bundles"]:
        required_packages.add("catboost")
    if "M07" in claims["model_bundles"]:
        required_packages.add("xgboost")
    if (
        environment.get("python") != sys.version.split()[0]
        or environment.get("platform") != platform.system()
        or environment.get("machine") != platform.machine()
        or not environment.get("packages")
        or not required_packages.issubset(environment["packages"])
        or any(
            metadata.version(name) != version
            for name, version in environment["packages"].items()
        )
    ):
        raise ValueError("Strict dependency/environment identity differs")
    split = _read_json(_claim_file(root, claims["split"], "split"))
    if split.get("periods") != claims["split"]["periods"]:
        raise ValueError("Strict split metadata differs")
    periods = claims["split"]["periods"]
    if set(periods) != {"train", "validation", "calibration", "evaluation"} or any(
        periods[a][1] >= periods[b][0]
        for a, b in (
            ("train", "validation"),
            ("validation", "calibration"),
            ("calibration", "evaluation"),
        )
    ):
        raise ValueError("Strict temporal split order differs")
    partition = claims["calibration_partition"]
    fit_weeks = partition["fit_weeks"]
    selection_weeks = partition["selection_weeks"]
    calibration_weeks = list(
        range(periods["calibration"][0], periods["calibration"][1] + 1)
    )
    if (
        not fit_weeks
        or not selection_weeks
        or fit_weeks + selection_weeks != calibration_weeks
        or max(fit_weeks) >= min(selection_weeks)
    ):
        raise ValueError("Strict calibration fit/selection partition differs")
    registry = pd.read_csv(
        _claim_file(root, claims["feature_registry"], "feature registry")
    )
    if (
        not {"feature_name", "research_status"}.issubset(registry)
        or not registry.feature_name.is_unique
    ):
        raise ValueError("Strict feature registry is ambiguous")
    approved = set(
        registry.loc[registry.research_status == "research_eligible", "feature_name"]
    )
    if not set(names).issubset(approved):
        raise ValueError("Strict feature registry does not approve input schema")
    development_ids = set()
    for period in ("train", "validation", "calibration"):
        claim = claims["datasets"][period]
        if claim["weeks"] != periods[period]:
            raise ValueError(f"Strict split claim differs: {period}")
        frame = _period_frame(_claim_file(root, claim, period), names, claim, period)
        ids = set(frame.case_id)
        if development_ids.intersection(ids):
            raise ValueError("Development case_id overlap")
        development_ids.update(ids)
    evaluation = claims["evaluation"]
    if evaluation["weeks"] != periods["evaluation"] or evaluation["rows"] <= 0:
        raise ValueError("Strict evaluation period claim differs")
    _inside(root, evaluation["path"])
    # The evaluation file itself is deliberately not opened in this method.
    for label in ("reference_bins", "policies", "selection", "scorecard"):
        _claim_file(root, claims[label], label)
    if (
        claims["reference_bins"]["train_sha256"]
        != claims["datasets"]["train"]["sha256"]
        or claims["selection"]["train_sha256"] != claims["datasets"]["train"]["sha256"]
        or claims["policies"]["development_sha256"]
        != claims["datasets"]["calibration"]["sha256"]
        or claims["policies"]["development_weeks"] != selection_weeks
    ):
        raise ValueError("Strict reference, selection or policy lineage differs")
    scorecard = claims["scorecard"]
    if (
        scorecard["model_id"] not in claims["model_bundles"]
        or scorecard["model_sha256"]
        != claims["model_bundles"][scorecard["model_id"]]["model"]["sha256"]
    ):
        raise ValueError("Strict scorecard model lineage differs")
    for model_id, model in claims["model_bundles"].items():
        if (
            model["feature_names"] != names
            or model["train_sha256"] != claims["datasets"]["train"]["sha256"]
            or model["calibration_sha256"]
            != claims["datasets"]["calibration"]["sha256"]
            or model["calibrator_fit_weeks"] != fit_weeks
            or not model["source_paths"]
            or not set(model["source_paths"]).issubset(claims["source_sha256"])
        ):
            raise ValueError(f"Strict model linkage differs: {model_id}")
        for label in ("model", "calibrator", "bundle"):
            _claim_file(root, model[label], f"{model_id} {label}")
    return StrictPreflight(
        root, manifest_path, trusted_sha256, claims, frozenset(development_ids)
    )
