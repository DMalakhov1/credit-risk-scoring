"""Run the shared FAST benchmark; default is synthetic and cloud safe."""

import argparse
import json
from pathlib import Path

from credit_risk.benchmark import run_fast_benchmark


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=root / "configs/compute/local.yaml"
    )
    parser.add_argument(
        "--dataset-mode", choices=("synthetic", "research"), default="synthetic"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--cloud-data-authorized", action="store_true")
    parser.add_argument("--source-commit-sha", default=None)
    args = parser.parse_args()
    result = run_fast_benchmark(
        root,
        args.config,
        dataset_mode=args.dataset_mode,
        seed=args.seed,
        model_ids=tuple(args.models) if args.models else None,
        cloud_data_authorized=args.cloud_data_authorized,
        source_commit_sha=args.source_commit_sha,
    )
    print(json.dumps(result, indent=2))
    if any(trial["status"] == "failed" for trial in result["trials"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
