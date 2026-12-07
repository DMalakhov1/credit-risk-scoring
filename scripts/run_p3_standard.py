"""Run M03 or M04 local STANDARD, each as a separate checkpoint."""

import argparse
import json
from pathlib import Path

from credit_risk.p3_standard import run_p3_standard


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("m03", "m04"), required=True)
    args = parser.parse_args()
    result = run_p3_standard(Path(__file__).resolve().parents[1], stage=args.stage)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
