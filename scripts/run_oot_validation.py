"""Apply the pre-OOT freeze to the independent research holdout."""

import json
from pathlib import Path

from credit_risk.oot_validation import run_oot_validation

if __name__ == "__main__":
    result = run_oot_validation(Path(__file__).resolve().parents[1])
    print(
        json.dumps(
            {key: result[key] for key in ("run_hash", "rows", "bad", "complete")}
        )
    )
