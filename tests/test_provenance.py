"""Synthetic execution boundaries for strict and historical provenance."""

import json
import platform
import sys
from importlib import metadata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from credit_risk import provenance, report
from credit_risk.calibration import CalibratedModel
from credit_risk.compute import sha256_file, stable_hash
from credit_risk.mart_validation import SERVICE_FIELDS
from credit_risk.scorecard import score_scale
from credit_risk.strict_execution import score_verified_run


def test_strict_execution_preflight_precedes_bundle_and_evaluation(
    strict_tree, monkeypatch
):
    root, _, path, digest = strict_tree
    result = score_verified_run(root, path, digest, "M00")
    assert result.columns.tolist() == ["case_id", "method", "pd_bad"]
    assert result.case_id.tolist() == [11, 12]
    assert result.method.tolist() == ["raw", "raw"]
    (root / "configs/run.yaml").write_text("seed: 99\n")
    calls = []
    original_read = pd.read_parquet
    original_load = joblib.load

    def guarded_read(target, *args, **kwargs):
        if Path(target).name == "evaluation.parquet":
            calls.append("evaluation")
        return original_read(target, *args, **kwargs)

    def guarded_load(target, *args, **kwargs):
        calls.append("bundle")
        return original_load(target, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guarded_read)
    monkeypatch.setattr(joblib, "load", guarded_load)
    with pytest.raises(ValueError, match="Provenance hash differs"):
        score_verified_run(root, path, digest, "M00")
    assert calls == []


def test_strict_execution_rechecks_split_before_bundle(strict_tree, monkeypatch):
    root, _, path, digest = strict_tree
    original = provenance.verify_strict_preflight

    def tamper_after_preflight(*args, **kwargs):
        checked = original(*args, **kwargs)
        (root / "split.json").write_text('{"periods": {}}')
        return checked

    monkeypatch.setattr(
        "credit_risk.strict_execution.verify_strict_preflight", tamper_after_preflight
    )
    with pytest.raises(ValueError, match="Provenance hash differs"):
        score_verified_run(root, path, digest, "M00")


def _put(root: Path, name: str, content: str) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


def _claim(root: Path, name: str) -> dict:
    return {"path": name, "sha256": sha256_file(root / name)}


def _commit_claims(root: Path, claims: dict) -> tuple[Path, str]:
    path = _put(root, "claims.json", json.dumps(claims, sort_keys=True))
    return path, sha256_file(path)


@pytest.fixture
def strict_tree(tmp_path):
    root = tmp_path
    _put(root, "src/scoring.py", "# synthetic scoring dependency\n")
    _put(root, "configs/run.yaml", "seed: 42\n")
    _put(
        root,
        "registry.csv",
        "feature_name,research_status\np,research_eligible\nq,research_eligible\n",
    )
    periods = {
        "train": [50, 51],
        "validation": [72, 73],
        "calibration": [81, 85],
        "evaluation": [86, 87],
    }
    _put(root, "split.json", json.dumps({"periods": periods}))
    for name in ("reference", "policies", "selection", "scorecard"):
        _put(root, f"{name}.json", json.dumps({"synthetic": name}))
    frames = {
        "train": ([1, 2, 3, 4], [50, 50, 51, 51], [0, 0, 1, 1]),
        "validation": ([5, 6], [72, 73], [0, 1]),
        "calibration": ([7, 8, 9, 10], [81, 82, 84, 85], [0, 1, 0, 1]),
        "evaluation": ([11, 12], [86, 87], [0, 1]),
    }
    for name, (ids, weeks, labels) in frames.items():
        n = len(ids)
        frame = pd.DataFrame(
            {
                "case_id": ids,
                "date_decision": ["2020-01-01"] * n,
                "MONTH": ["2020-01"] * n,
                "WEEK_NUM": weeks,
                "target": labels,
                "p": np.linspace(0.1, 0.9, n),
                "q": np.linspace(0.9, 0.1, n),
            }
        )
        assert frame.columns.tolist() == SERVICE_FIELDS + ["p", "q"]
        frame.to_parquet(root / f"{name}.parquet", index=False)
    x = pd.read_parquet(root / "train.parquet")[["p", "q"]]
    y = pd.read_parquet(root / "train.parquet")["target"]
    model = LogisticRegression().fit(x, y)
    joblib.dump(model, root / "model.joblib")
    joblib.dump(None, root / "calibrator.joblib")
    joblib.dump(
        CalibratedModel(model, None, "raw", 1e-6, ["p", "q"]),
        root / "bundle.joblib",
    )
    datasets = {
        name: {
            **_claim(root, f"{name}.parquet"),
            "weeks": periods[name],
            "rows": len(frames[name][0]),
        }
        for name in ("train", "validation", "calibration")
    }
    claims = {
        "schema_version": "strict-1",
        "source_sha256": {"src/scoring.py": sha256_file(root / "src/scoring.py")},
        "config_sha256": {"configs/run.yaml": sha256_file(root / "configs/run.yaml")},
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.system(),
            "machine": platform.machine(),
            "packages": {
                name: metadata.version(name)
                for name in ("numpy", "pandas", "scikit-learn", "joblib")
            },
        },
        "input_schema": ["p", "q"],
        "split": {**_claim(root, "split.json"), "periods": periods},
        "calibration_partition": {
            "fit_weeks": [81, 82, 83],
            "selection_weeks": [84, 85],
        },
        "datasets": datasets,
        "evaluation": {
            **_claim(root, "evaluation.parquet"),
            "weeks": periods["evaluation"],
            "rows": 2,
        },
        "feature_registry": _claim(root, "registry.csv"),
        "reference_bins": {
            **_claim(root, "reference.json"),
            "train_sha256": datasets["train"]["sha256"],
        },
        "policies": {
            **_claim(root, "policies.json"),
            "development_sha256": datasets["calibration"]["sha256"],
            "development_weeks": [84, 85],
        },
        "selection": {
            **_claim(root, "selection.json"),
            "train_sha256": datasets["train"]["sha256"],
        },
        "scorecard": {
            **_claim(root, "scorecard.json"),
            "model_id": "M00",
            "model_sha256": sha256_file(root / "model.joblib"),
        },
        "model_bundles": {
            "M00": {
                "model": _claim(root, "model.joblib"),
                "calibrator": _claim(root, "calibrator.joblib"),
                "bundle": _claim(root, "bundle.joblib"),
                "source_paths": ["src/scoring.py"],
                "feature_names": ["p", "q"],
                "train_sha256": datasets["train"]["sha256"],
                "calibration_sha256": datasets["calibration"]["sha256"],
                "calibrator_fit_weeks": [81, 82, 83],
            }
        },
    }
    path, digest = _commit_claims(root, claims)
    return root, claims, path, digest


def test_strict_synthetic_workflow_loads_checked_bundle(strict_tree):
    root, _, path, digest = strict_tree
    verified = provenance.verify_strict_preflight(root, path, trusted_sha256=digest)
    bundle = verified.load_bundle("M00")
    evaluation = verified.read_evaluation()
    probability = bundle.predict_proba(evaluation[["p", "q"]])
    assert probability.shape == (2, 2)
    np.testing.assert_allclose(probability.sum(axis=1), 1)
    with pytest.raises(ValueError, match="order"):
        bundle.predict_proba(evaluation[["q", "p"]])


@pytest.mark.parametrize(
    ("path", "pattern"),
    [
        ("model.joblib", "M00 model"),
        ("calibrator.joblib", "M00 calibrator"),
        ("src/scoring.py", "source_sha256"),
        ("configs/run.yaml", "config_sha256"),
        ("reference.json", "reference_bins"),
        ("policies.json", "policies"),
        ("selection.json", "selection"),
        ("scorecard.json", "scorecard"),
        ("registry.csv", "feature registry"),
    ],
)
def test_strict_preflight_rejects_tampered_dependency(strict_tree, path, pattern):
    root, _, manifest, digest = strict_tree
    (root / path).write_bytes((root / path).read_bytes() + b"tampered")
    with pytest.raises(ValueError, match=pattern):
        provenance.verify_strict_preflight(root, manifest, trusted_sha256=digest)


def test_strict_preflight_rejects_missing_or_untrusted_manifest(strict_tree):
    root, claims, path, digest = strict_tree
    with pytest.raises(ValueError, match="strict manifest"):
        provenance.verify_strict_preflight(
            root, root / "missing.json", trusted_sha256=digest
        )
    claims.pop("source_sha256")
    _commit_claims(root, claims)
    with pytest.raises(ValueError, match="strict manifest"):
        provenance.verify_strict_preflight(root, path, trusted_sha256=digest)
    with pytest.raises(ValueError, match="Incomplete strict"):
        provenance.verify_strict_preflight(root, path, trusted_sha256=sha256_file(path))


def test_strict_preflight_rejects_wrong_order_split_and_overlap(strict_tree):
    root, claims, _, _ = strict_tree
    claims["input_schema"] = ["q", "p"]
    path, digest = _commit_claims(root, claims)
    with pytest.raises(ValueError, match="schema/order"):
        provenance.verify_strict_preflight(root, path, trusted_sha256=digest)
    claims["input_schema"] = ["p", "q"]
    claims["split"]["periods"]["validation"] = [50, 73]
    _put(root, "split.json", json.dumps({"periods": claims["split"]["periods"]}))
    claims["split"]["sha256"] = sha256_file(root / "split.json")
    path, digest = _commit_claims(root, claims)
    with pytest.raises(ValueError, match="temporal split"):
        provenance.verify_strict_preflight(root, path, trusted_sha256=digest)


def test_strict_preflight_rejects_development_and_evaluation_key_overlap(strict_tree):
    root, claims, _, _ = strict_tree
    frame = pd.read_parquet(root / "validation.parquet")
    frame.loc[0, "case_id"] = 1
    frame.to_parquet(root / "validation.parquet", index=False)
    claims["datasets"]["validation"]["sha256"] = sha256_file(
        root / "validation.parquet"
    )
    path, digest = _commit_claims(root, claims)
    with pytest.raises(ValueError, match="case_id overlap"):
        provenance.verify_strict_preflight(root, path, trusted_sha256=digest)
    frame.loc[0, "case_id"] = 5
    frame.to_parquet(root / "validation.parquet", index=False)
    claims["datasets"]["validation"]["sha256"] = sha256_file(
        root / "validation.parquet"
    )
    frame = pd.read_parquet(root / "evaluation.parquet")
    frame.loc[0, "case_id"] = 1
    frame.to_parquet(root / "evaluation.parquet", index=False)
    claims["evaluation"]["sha256"] = sha256_file(root / "evaluation.parquet")
    path, digest = _commit_claims(root, claims)
    verified = provenance.verify_strict_preflight(root, path, trusted_sha256=digest)
    with pytest.raises(ValueError, match="Evaluation case_id overlaps"):
        verified.read_evaluation()


def test_strict_preflight_never_reads_evaluation_before_success(
    strict_tree, monkeypatch
):
    root, _, path, digest = strict_tree
    _put(root, "src/scoring.py", "changed\n")
    real_read = provenance.pd.read_parquet

    def guarded_read(path, *args, **kwargs):
        if Path(path).name == "evaluation.parquet":
            pytest.fail("Evaluation was read before preflight")
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(provenance.pd, "read_parquet", guarded_read)
    with pytest.raises(ValueError, match="source_sha256"):
        provenance.verify_strict_preflight(root, path, trusted_sha256=digest)


def test_strict_bundle_rejects_wrong_bad_class_mapping(strict_tree):
    root, claims, _, _ = strict_tree
    bundle = joblib.load(root / "bundle.joblib")
    bundle.base_model.classes_ = np.array([1, 0])
    joblib.dump(bundle, root / "bundle.joblib")
    claims["model_bundles"]["M00"]["bundle"]["sha256"] = sha256_file(
        root / "bundle.joblib"
    )
    path, digest = _commit_claims(root, claims)
    verified = provenance.verify_strict_preflight(root, path, trusted_sha256=digest)
    with pytest.raises(ValueError, match="Bad-class"):
        verified.load_bundle("M00")


def test_strict_preflight_rejects_environment_and_lineage_drift(strict_tree):
    root, claims, _, _ = strict_tree
    claims["environment"]["packages"]["scikit-learn"] = "0.0.0"
    path, digest = _commit_claims(root, claims)
    with pytest.raises(ValueError, match="environment"):
        provenance.verify_strict_preflight(root, path, trusted_sha256=digest)
    claims["environment"]["packages"]["scikit-learn"] = metadata.version("scikit-learn")
    claims["policies"]["development_sha256"] = "0" * 64
    path, digest = _commit_claims(root, claims)
    with pytest.raises(ValueError, match="lineage"):
        provenance.verify_strict_preflight(root, path, trusted_sha256=digest)


def test_strict_partition_and_post_preflight_dependency_are_enforced(
    strict_tree, monkeypatch
):
    root, claims, _, _ = strict_tree
    claims["calibration_partition"]["fit_weeks"] = [81, 82, 84]
    path, digest = _commit_claims(root, claims)
    with pytest.raises(ValueError, match="fit/selection"):
        provenance.verify_strict_preflight(root, path, trusted_sha256=digest)
    claims["calibration_partition"]["fit_weeks"] = [81, 82, 83]
    path, digest = _commit_claims(root, claims)
    verified = provenance.verify_strict_preflight(root, path, trusted_sha256=digest)
    _put(root, "configs/run.yaml", "seed: 1\n")
    monkeypatch.setattr(
        provenance.joblib,
        "load",
        lambda *args: pytest.fail("Unverified bundle deserialization"),
    )
    with pytest.raises(ValueError, match="config_sha256"):
        verified.load_bundle("M00")


@pytest.fixture
def historical_aux_tree(tmp_path):
    root = tmp_path
    p3 = root / "data/processed/p3_standard/0c9ece194f8f25e2"
    p3.mkdir(parents=True)
    (p3 / "M03.joblib").write_bytes(b"synthetic M03")
    (p3 / "M04.joblib").write_bytes(b"synthetic M04")
    m03 = {"run_hash": "r", "model_sha256": sha256_file(p3 / "M03.joblib")}
    m04 = {
        "run_hash": "r",
        "model_sha256": sha256_file(p3 / "M04.joblib"),
        "selection_plan_hash": "",
        "output_feature_names": ["woe__x"],
        "lineage": {"woe__x": {"source": "x"}},
        "coefficients": {"intercept": -1.0, "by_feature": {"woe__x": 0.25}},
        "binning_diagnostics": {
            "x": {
                "rows": [
                    {
                        "bin": "bin_0",
                        "count": 4,
                        "lower_bound": None,
                        "upper_bound": None,
                        "woe": 0.5,
                    }
                ]
            }
        },
    }
    plan = {
        "run_hash": "r",
        "m03_model_sha256": m03["model_sha256"],
        "selected_names": ["woe__x"],
    }
    plan["plan_hash"] = stable_hash(plan)
    m04["selection_plan_hash"] = plan["plan_hash"]
    factor, offset = score_scale()
    scorecard = {
        "run_hash": "r",
        "model_sha256": m04["model_sha256"],
        "source_code_sha256": "a" * 64,
        "selected_feature_names": ["woe__x"],
        "lineage": m04["lineage"],
        "factor": factor,
        "offset": offset,
        "base_score": 600,
        "base_good_bad_odds": 20,
        "pdo": 50,
        "base_points": offset + factor,
        "bin_points": {
            "x": [
                {
                    **m04["binning_diagnostics"]["x"]["rows"][0],
                    "count_train": 4,
                    "points": -factor * 0.25 * 0.5,
                }
            ]
        },
    }
    del scorecard["bin_points"]["x"][0]["count"]
    for name, value in [
        ("manifest.json", {"run_hash": "r", "feature_names": ["x"]}),
        ("M03.json", m03),
        ("M04.json", m04),
        ("selection_plan.json", plan),
        ("M04.scorecard.json", scorecard),
    ]:
        (p3 / name).write_text(json.dumps(value))
    data = root / "data/processed"
    _put(
        root,
        "data/processed/04_feature_registry.csv",
        "feature_name,research_status\nx,research_eligible\n",
    )
    _put(root, "data/processed/04_derived_feature_spec.csv", "feature_name\n")
    freeze = {"input_schema": ["x"], "models_and_calibrators": {}}
    for model in ("M04", "M05", "M07"):
        freeze["models_and_calibrators"][model] = {
            "base_sha256": m04["model_sha256"] if model == "M04" else "b" * 64
        }
        cal = {
            "feature_names": ["x"],
            "base": {"sha256": freeze["models_and_calibrators"][model]["base_sha256"]},
            "input_sha256": {
                "registry": sha256_file(data / "04_feature_registry.csv"),
                "derived_spec": sha256_file(data / "04_derived_feature_spec.csv"),
            },
            "source_sha256": {"src/credit_risk/scorecard.py": "a" * 64},
        }
        _put(
            root,
            f"data/processed/calibration_standard/{provenance.CALIBRATION_RUNS[model]}/manifest.json",
            json.dumps(cal),
        )
    return root, freeze


def test_historical_auxiliary_links_and_tamper(historical_aux_tree):
    root, freeze = historical_aux_tree
    assert provenance._historical_auxiliaries(root, freeze)["scorecard_model_sha256"]
    scorecard = root / "data/processed/p3_standard/0c9ece194f8f25e2/M04.scorecard.json"
    value = json.loads(scorecard.read_text())
    value["bin_points"]["x"][0]["points"] += 1
    scorecard.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="points differ"):
        provenance._historical_auxiliaries(root, freeze)


def test_historical_mode_discloses_limits_and_rejects_new_source_drift(
    historical_aux_tree, monkeypatch
):
    root, freeze = historical_aux_tree
    freeze["freeze_id"] = provenance.FREEZE_ID
    freeze["versions"] = provenance.package_versions()
    monkeypatch.setattr(provenance, "verify_frozen_inputs", lambda path: freeze)
    source = _put(root, "src/scoring.py", "# synthetic historical scoring\n")
    for model in ("M04", "M05", "M07"):
        base_dir = root / provenance.MODEL_PATHS[model]
        base_dir.mkdir(parents=True, exist_ok=True)
        base_manifest = base_dir / "manifest.json"
        previous = (
            json.loads(base_manifest.read_text()) if base_manifest.exists() else {}
        )
        (base_dir / "manifest.json").write_text(
            json.dumps(
                {
                    **previous,
                    "versions": freeze["versions"],
                    "source_hashes": {"src/scoring.py": sha256_file(source)},
                }
            )
        )
        cal = (
            root
            / "data/processed/calibration_standard"
            / provenance.CALIBRATION_RUNS[model]
            / "manifest.json"
        )
        value = json.loads(cal.read_text())
        value["versions"] = freeze["versions"]
        cal.write_text(json.dumps(value))
    frozen = _put(
        root,
        "data/processed/development_freeze/a6e6aa62dc6eafd5/freeze_manifest.json",
        "synthetic historical freeze",
    )
    oot_metadata = _put(
        root, "data/processed/oot_mart_metadata.json", "synthetic metadata"
    )
    oot_mart = root / "data/processed/feature_mart_oot.parquet"
    oot_mart.write_bytes(b"synthetic sealed evaluation bytes")
    _put(
        root,
        f"data/processed/oot_validation/{provenance.HISTORICAL_OOT_RUN}/manifest.json",
        json.dumps(
            {
                "freeze_id": provenance.FREEZE_ID,
                "run_hash": provenance.HISTORICAL_OOT_RUN,
                "complete": True,
                "freeze_manifest_sha256": sha256_file(frozen),
                "oot_mart_metadata_sha256": sha256_file(oot_metadata),
                "oot_mart_sha256": sha256_file(oot_mart),
                "artifact_sha256": {},
                "source_sha256": {"src/scoring.py": sha256_file(source)},
            }
        ),
    )
    verified = provenance.verify_historical_v1(root)
    assert verified["mode"] == "historical_v1_post_oot_read_only"
    assert "after the original OOT opening" in verified["limitation"]
    source.write_text("# changed executable scoring\n")
    with pytest.raises(ValueError, match="source drift"):
        provenance.verify_historical_v1(root)


def test_report_rejects_auxiliary_failure_before_read(tmp_path, monkeypatch):
    def reject(root):
        raise ValueError("auxiliary linkage differs")

    monkeypatch.setattr(report, "verify_historical_v1", reject)
    monkeypatch.setattr(
        report.pd,
        "read_csv",
        lambda *args, **kwargs: pytest.fail("Auxiliary read before preflight"),
    )
    with pytest.raises(ValueError, match="auxiliary linkage"):
        report.load_report_data(tmp_path)
