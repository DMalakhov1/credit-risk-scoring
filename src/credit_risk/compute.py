"""Small cross-platform helpers for reproducible, bounded experiments."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from threading import Event, Thread
from typing import Iterator

import psutil
import yaml


@dataclass(frozen=True)
class ComputeConfig:
    environment: str
    device: str
    threads: int
    data_root: Path
    artifact_root: Path


def load_compute_config(path: Path, project_root: Path) -> ComputeConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Compute config must be a mapping")
    environment = raw.get("environment")
    device = raw.get("device")
    threads = raw.get("threads")
    if environment not in {"LOCAL", "COLAB_CPU", "COLAB_GPU"}:
        raise ValueError("Unknown compute environment")
    if device != ("gpu" if environment == "COLAB_GPU" else "cpu"):
        raise ValueError("Device does not match compute environment")
    if type(threads) is not int or not 1 <= threads <= 4:
        raise ValueError("threads must be an integer from 1 to 4")

    def resolve(key: str) -> Path:
        value = raw.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing path: {key}")
        path_value = Path(value).expanduser()
        return (
            path_value if path_value.is_absolute() else project_root / path_value
        ).resolve()

    return ComputeConfig(
        environment=environment,
        device=device,
        threads=threads,
        data_root=resolve("data_root"),
        artifact_root=resolve("artifact_root"),
    )


def load_profile(path: Path, depth: str) -> dict:
    profiles = yaml.safe_load(path.read_text(encoding="utf-8"))
    if depth not in {"FAST", "STANDARD", "FULL"} or depth not in profiles:
        raise ValueError("Unknown experiment depth")
    profile = profiles[depth]
    if not isinstance(profile, dict):
        raise ValueError("Experiment profile must be a mapping")
    return profile


def limit_threads(threads: int) -> None:
    if not 1 <= threads <= 4:
        raise ValueError("Thread limit must be from 1 to 4")
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = str(threads)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


FINGERPRINT_PATHS = (
    "pyproject.toml",
    "src/credit_risk/__init__.py",
    "src/credit_risk/benchmark.py",
    "src/credit_risk/compute.py",
    "src/credit_risk/features.py",
    "src/credit_risk/mart_validation.py",
    "src/credit_risk/temporal_marts.py",
    "configs/research_features.yaml",
    "configs/compute/colab_cpu.yaml",
    "configs/compute/colab_gpu.yaml",
    "configs/compute/profiles.yaml",
    "notebooks/colab_runner.ipynb",
)


def fingerprint_from_hashes(hashes: dict[str, str]) -> str:
    """Use the same ordered source identity for a checkout or verified bundle."""
    digest = hashlib.sha256()
    for relative in FINGERPRINT_PATHS:
        digest.update(relative.encode("utf-8"))
        digest.update(bytes.fromhex(hashes[relative]))
    return digest.hexdigest()


def code_fingerprint(project_root: Path) -> str:
    return fingerprint_from_hashes(
        {
            relative: sha256_file(project_root / relative)
            for relative in FINGERPRINT_PATHS
        }
    )


def git_context(project_root: Path) -> dict[str, str | bool | None]:
    def run(*args: str) -> str | None:
        result = subprocess.run(
            ["git", *args],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain") if commit else None
    return {"commit_sha": commit, "dirty": bool(status) if status is not None else None}


def package_versions() -> dict[str, str | None]:
    names = (
        "numpy",
        "pandas",
        "duckdb",
        "pyarrow",
        "scikit-learn",
        "catboost",
        "xgboost",
        "psutil",
        "optbinning",
        "ortools",
        "ropwr",
    )
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def nvidia_gpus() -> list[dict[str, str]]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    return [
        {"name": parts[0].strip(), "memory_mib": parts[1].strip()}
        for line in result.stdout.splitlines()
        if len(parts := line.split(",", maxsplit=1)) == 2
    ]


def hardware_snapshot(path: Path) -> dict:
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage(path)
    gpu = {"nvidia": nvidia_gpus()}
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        gpu["other"] = "Apple Silicon GPU; CUDA unavailable to this benchmark"
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_physical": psutil.cpu_count(logical=False),
        "cpu_logical": psutil.cpu_count(logical=True),
        "ram_total_bytes": memory.total,
        "ram_available_bytes": memory.available,
        "disk_free_bytes": disk.free,
        "gpu": gpu,
    }


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as target:
            temporary = Path(target.name)
            json.dump(payload, target, indent=2, sort_keys=True)
            target.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _process_tree_rss() -> int:
    process = psutil.Process()
    total = 0
    try:
        children = process.children(recursive=True)
    except (OSError, psutil.Error):
        children = []
    for child in [process, *children]:
        try:
            total += child.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total


@contextmanager
def sampled_peak_rss(interval_seconds: float = 0.05) -> Iterator[dict[str, int]]:
    """Sample process+children RSS; short spikes between samples can be missed."""
    stop = Event()
    sample = {"peak_bytes": _process_tree_rss()}

    def poll() -> None:
        while not stop.wait(interval_seconds):
            sample["peak_bytes"] = max(sample["peak_bytes"], _process_tree_rss())

    thread = Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield sample
    finally:
        stop.set()
        thread.join(timeout=2)
        sample["peak_bytes"] = max(sample["peak_bytes"], _process_tree_rss())
