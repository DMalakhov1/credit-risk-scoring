"""Verify a manually downloaded synthetic Colab run without unpickling models."""

import argparse
import json
from pathlib import Path

from credit_risk.benchmark import verify_returned_cloud_run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--archive", type=Path, help="Original local Colab source ZIP")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(
        json.dumps(
            verify_returned_cloud_run(args.run_directory, root, args.archive), indent=2
        )
    )


if __name__ == "__main__":
    main()
