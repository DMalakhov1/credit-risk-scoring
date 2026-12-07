"""Synthetic checks for compute profiles and resumable FAST trials."""

import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from credit_risk.benchmark import (
    MODEL_IDS,
    _run_trial,
    _sample_train,
    _synthetic_marts,
    _validate_mart,
    run_fast_benchmark,
    verify_returned_cloud_run,
)
from credit_risk.compute import (
    FINGERPRINT_PATHS,
    ComputeConfig,
    code_fingerprint,
    fingerprint_from_hashes,
    load_compute_config,
    load_profile,
    sha256_file,
    stable_hash,
)
from credit_risk.mart_validation import SERVICE_FIELDS
from credit_risk.temporal_marts import research_predictors

ROOT = Path(__file__).resolve().parents[1]


def test_compute_environment_and_depth_are_independent(tmp_path: Path) -> None:
    local = load_compute_config(ROOT / "configs/compute/local.yaml", ROOT)
    cloud = load_compute_config(ROOT / "configs/compute/colab_cpu.yaml", ROOT)
    assert local.environment == "LOCAL"
    assert cloud.environment == "COLAB_CPU"
    assert local.threads == cloud.threads == 2
    assert (
        load_profile(ROOT / "configs/compute/profiles.yaml", "FAST")["max_trees"] == 100
    )
    assert (
        load_profile(ROOT / "configs/compute/profiles.yaml", "FULL")["max_trees"] == 800
    )
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text(
        "environment: COLAB_GPU\ndevice: cpu\nthreads: 9\n"
        "data_root: data\nartifact_root: artifacts\n"
    )
    with pytest.raises(ValueError):
        load_compute_config(invalid, ROOT)


def test_fast_sampling_preserves_each_week_and_class_and_oot_is_rejected() -> None:
    names = research_predictors(ROOT)
    mart = pd.DataFrame({name: [1.0] * 40 for name in names})
    mart["case_id"] = range(40)
    mart["date_decision"] = "2020-01-01"
    mart["MONTH"] = "2020-01"
    mart["WEEK_NUM"] = [50] * 20 + [51] * 20
    mart["target"] = [0] * 10 + [1] * 10 + [0] * 10 + [1] * 10
    mart = mart[SERVICE_FIELDS + names]
    sample = _sample_train(mart, 0.05, 42)
    assert set(zip(sample.WEEK_NUM, sample.target)) == {
        (50, 0),
        (50, 1),
        (51, 0),
        (51, 1),
    }
    assert sample.WEEK_NUM.tolist() == sorted(sample.WEEK_NUM)
    _validate_mart(sample, names, 50, 71)
    with pytest.raises(ValueError):
        _validate_mart(sample, names, 86, 91)
    with pytest.raises(ValueError):
        _validate_mart(sample.assign(review=0), names, 50, 71)


def test_completed_trial_is_resumed_without_refit(tmp_path: Path) -> None:
    names = research_predictors(ROOT)
    train = pd.DataFrame({name: [0.0, 1.0, 2.0, 3.0] for name in names})
    validation = train.copy()
    y = pd.Series([0, 0, 1, 1])
    config = ComputeConfig("LOCAL", "cpu", 1, tmp_path, tmp_path)
    profile = load_profile(ROOT / "configs/compute/profiles.yaml", "FAST")
    args = ("M00", train, y, validation, y, names, config, profile, 42, tmp_path, "run")
    first = _run_trial(*args)
    assert first["status"] == "completed"
    result = json.loads((tmp_path / "M00.json").read_text())
    assert result["complete"] is True
    assert result["model_bytes"] > 0
    second = _run_trial(*args)
    assert second["status"] == "resumed"
    assert json.loads((tmp_path / "M00.json").read_text()) == result


@pytest.mark.parametrize("archive_identity", [False, True])
def test_returned_colab_run_checks_dataset_and_artifact_hashes(
    tmp_path: Path, archive_identity: bool
) -> None:
    names = research_predictors(ROOT)
    _, _, dataset_hash = _synthetic_marts(names, 42)
    archive_path = tmp_path / "source.zip"
    if archive_identity:
        hashes = {}
        with zipfile.ZipFile(archive_path, "w") as archive:
            for name in FINGERPRINT_PATHS:
                data = (ROOT / name).read_bytes()
                if name == "notebooks/colab_runner.ipynb":
                    notebook = json.loads(data)
                    notebook["metadata"]["test_execution"] = True
                    data = json.dumps(notebook).encode()
                hashes[name] = hashlib.sha256(data).hexdigest()
                archive.writestr(f"credit-risk-colab-fast/{name}", data)
            archive.writestr(
                "credit-risk-colab-fast/BUNDLE_MANIFEST.json",
                json.dumps({"files": hashes}),
            )
    else:
        archive_path.write_bytes(b"unused for commit identity")
    identity = {
        "environment": "COLAB_CPU",
        "device": "cpu",
        "depth": "FAST",
        "threads": 2,
        "profile": load_profile(ROOT / "configs/compute/profiles.yaml", "FAST"),
        "seed": 42,
        "dataset_mode": "synthetic",
        "dataset_hashes": {"synthetic_generator": dataset_hash},
        "code_fingerprint": fingerprint_from_hashes(hashes)
        if archive_identity
        else code_fingerprint(ROOT),
        "source_archive_sha256": sha256_file(archive_path)
        if archive_identity
        else None,
        "git": {
            "commit_sha": None if archive_identity else "b" * 40,
            "dirty": None if archive_identity else False,
        },
        "versions": {},
        "feature_names": names,
    }
    run_hash = stable_hash(identity)
    directory = tmp_path / run_hash[:16]
    directory.mkdir()
    (directory / "manifest.json").write_text(
        json.dumps({**identity, "run_hash": run_hash})
    )
    for model_id in MODEL_IDS:
        model_path = directory / f"{model_id}.joblib"
        model_path.write_bytes(model_id.encode())
        (directory / f"{model_id}.json").write_text(
            json.dumps(
                {
                    "complete": True,
                    "model_id": model_id,
                    "trial_hash": stable_hash(
                        {"run_hash": run_hash, "model_id": model_id}
                    ),
                    "model_sha256": sha256_file(model_path),
                }
            )
        )
    assert verify_returned_cloud_run(
        directory, ROOT, archive_path if archive_identity else None
    )["verified_trials"] == list(MODEL_IDS)
    if archive_identity:
        with pytest.raises(ValueError, match="archive SHA-256"):
            verify_returned_cloud_run(directory, ROOT)
        assert fingerprint_from_hashes(hashes) != code_fingerprint(ROOT)
        original_archive = archive_path.read_bytes()
        with zipfile.ZipFile(archive_path) as archive:
            source_bytes = {
                name: archive.read(f"credit-risk-colab-fast/{name}") for name in hashes
            }
        with zipfile.ZipFile(archive_path, "w") as archive:
            for name in hashes:
                data = source_bytes[name]
                if name == "src/credit_risk/benchmark.py":
                    data += b"\n# changed source\n"
                archive.writestr(f"credit-risk-colab-fast/{name}", data)
            archive.writestr(
                "credit-risk-colab-fast/BUNDLE_MANIFEST.json",
                json.dumps({"files": hashes}),
            )
        changed = json.loads((directory / "manifest.json").read_text())
        changed["source_archive_sha256"] = sha256_file(archive_path)
        (directory / "manifest.json").write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="Source bundle file hash differs"):
            verify_returned_cloud_run(directory, ROOT, archive_path)
        altered_hashes = dict(hashes)
        altered_hashes["src/credit_risk/benchmark.py"] = hashlib.sha256(
            source_bytes["src/credit_risk/benchmark.py"] + b"\n# changed source\n"
        ).hexdigest()
        with zipfile.ZipFile(archive_path, "w") as archive:
            for name in hashes:
                data = source_bytes[name]
                if name == "src/credit_risk/benchmark.py":
                    data += b"\n# changed source\n"
                archive.writestr(f"credit-risk-colab-fast/{name}", data)
            archive.writestr(
                "credit-risk-colab-fast/BUNDLE_MANIFEST.json",
                json.dumps({"files": altered_hashes}),
            )
        changed["source_archive_sha256"] = sha256_file(archive_path)
        (directory / "manifest.json").write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="code fingerprint differs"):
            verify_returned_cloud_run(directory, ROOT, archive_path)
        (directory / "manifest.json").write_text(
            json.dumps({**identity, "run_hash": run_hash})
        )
        archive_path.write_bytes(original_archive)
    (directory / "M05.joblib").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        verify_returned_cloud_run(
            directory, ROOT, archive_path if archive_identity else None
        )


def test_cloud_research_data_needs_separate_authorization() -> None:
    with pytest.raises(PermissionError):
        run_fast_benchmark(
            ROOT,
            ROOT / "configs/compute/colab_cpu.yaml",
            dataset_mode="research",
        )
