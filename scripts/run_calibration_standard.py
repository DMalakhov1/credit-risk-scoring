"""Run one saved-model calibration checkpoint on development weeks 81–85."""

import argparse
import json
from pathlib import Path

from credit_risk.calibration import run_calibration


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", choices=("M04", "M05", "M07"), required=True)
    args = parser.parse_args()
    result = run_calibration(Path(__file__).resolve().parents[1], args.model_id)
    print(
        json.dumps(
            {
                "model_id": args.model_id,
                "run_hash": result["run_hash"],
                "chosen_method": result["chosen_method"],
            }
        )
    )


if __name__ == "__main__":
    main()
