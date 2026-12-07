"""Run or resume local research-only FAST baselines; no Calibration or OOT."""

import argparse
import json
from pathlib import Path

from credit_risk.baseline_fast import run_baseline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-mode", choices=("synthetic", "research"), default="synthetic"
    )
    parser.add_argument("--depth", choices=("FAST", "STANDARD"), default="FAST")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(
        json.dumps(
            run_baseline(root, depth=args.depth, mode=args.dataset_mode), indent=2
        )
    )


if __name__ == "__main__":
    main()
