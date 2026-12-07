"""Build a deterministic, code-only ZIP for the synthetic Colab FAST runner."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "credit-risk-colab-fast"
FILES = (
    "pyproject.toml",
    "README.md",
    "COLAB_SETUP.md",
    "notebooks/colab_runner.ipynb",
    "configs/research_features.yaml",
    "configs/compute/colab_cpu.yaml",
    "configs/compute/colab_gpu.yaml",
    "configs/compute/profiles.yaml",
    "src/credit_risk/__init__.py",
    "src/credit_risk/benchmark.py",
    "src/credit_risk/compute.py",
    "src/credit_risk/features.py",
    "src/credit_risk/mart_validation.py",
    "src/credit_risk/temporal_marts.py",
)


def build() -> tuple[Path, str]:
    output = ROOT / "dist/credit-risk-colab-fast.zip"
    output.parent.mkdir(exist_ok=True)
    payload: dict[str, bytes] = {}
    for relative in FILES:
        path = ROOT / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or symlinked bundle source: {relative}")
        payload[relative] = path.read_bytes()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in payload.items()}
    manifest = {
        "purpose": "synthetic FAST benchmark in Colab; no credit data",
        "files": hashes,
        "git_commit_sha": None,
        "identity_note": (
            "This archive includes uncommitted local code; "
            "Git HEAD is not its identity."
        ),
    }
    payload["BUNDLE_MANIFEST.json"] = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative, data in sorted(payload.items()):
            member = zipfile.ZipInfo(f"{PREFIX}/{relative}", (2020, 1, 1, 0, 0, 0))
            member.compress_type = zipfile.ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            archive.writestr(member, data)
    checksum = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".zip.sha256").write_text(
        f"{checksum}  {output.name}\n", encoding="utf-8"
    )
    output.with_suffix(".manifest.json").write_bytes(payload["BUNDLE_MANIFEST.json"])
    return output, checksum


if __name__ == "__main__":
    path, digest = build()
    print(path)
    print(digest)
