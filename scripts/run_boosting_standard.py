"""Run one checkpointed local STANDARD native boosting trial."""

import argparse
import json
from pathlib import Path

from credit_risk.boosting_standard import run_boosting_standard


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", choices=("M05", "M07"), required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run_boosting_standard(
                Path(__file__).resolve().parents[1], model_id=args.model_id
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
