"""Rebuild Train-only metadata into a new directory; never replace v1.0 files."""

import argparse
import json
from pathlib import Path

import pandas as pd

from credit_risk.compute import sha256_file
from credit_risk.mart_validation import SERVICE_FIELDS
from credit_risk.research_metadata import load_research_run, rebuild_metadata

HISTORICAL = {
    "registry": "data/processed/04_feature_registry.csv",
    "derived_spec": "data/processed/04_derived_feature_spec.csv",
    "candidates": "data/processed/04_research_candidate_list.csv",
    "lineage": "data/processed/feature_mart_train_lineage.csv",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--config", type=Path, default=Path("configs/research_run_v1.yaml")
    )
    parser.add_argument("--compare-historical", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    config_path = args.config if args.config.is_absolute() else root / args.config
    config = load_research_run(config_path, root)
    artifacts = rebuild_metadata(config)
    if args.compare_historical:
        for name, relative in HISTORICAL.items():
            saved = pd.read_csv(root / relative)
            pd.testing.assert_frame_equal(
                artifacts[name],
                saved,
                check_dtype=False,
                check_exact=False,
                rtol=0,
                atol=1e-12,
            )
    if config.output.exists():
        raise FileExistsError(f"Refusing to overwrite metadata: {config.output}")
    config.output.mkdir(parents=True)
    hashes = {}
    for name, frame in artifacts.items():
        target = config.output / f"{name}.csv"
        frame.to_csv(target, index=False)
        hashes[target.name] = sha256_file(target)
    manifest = {
        "scope": config.scope,
        "run_config_sha256": sha256_file(config_path),
        "source_sha256": config.source_sha256,
        "split_sha256": sha256_file(config.split),
        "whitelist_sha256": sha256_file(config.whitelist),
        "decisions_sha256": sha256_file(config.decisions),
        "periods": {name: vars(value) for name, value in config.periods.items()},
        "predictors": artifacts["candidates"].feature_name.tolist(),
        "input_schema": (
            SERVICE_FIELDS + artifacts["candidates"].feature_name.tolist()
        ),
        "artifact_sha256": hashes,
        "historical_semantic_match": args.compare_historical,
        "research_input_validation": (
            "Train SQL schema, rows, key, time, target and whitelist passed"
        ),
    }
    (config.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Metadata written: {config.output}; historical_match={args.compare_historical}"
    )


if __name__ == "__main__":
    main()
