"""Run M03 P3 locally at FAST depth; synthetic by default."""

import argparse
import json
from pathlib import Path

from credit_risk.p3_fast import run_p3_fast


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-mode", choices=("synthetic", "research"), default="synthetic"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run_p3_fast(Path(__file__).resolve().parents[1], mode=args.dataset_mode),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
