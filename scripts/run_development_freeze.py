"""Build TASK-014 development diagnostics and a pre-OOT freeze from saved runs."""

import json
from pathlib import Path

from credit_risk.development_freeze import run_development_freeze

if __name__ == "__main__":
    result = run_development_freeze(Path(__file__).resolve().parents[1])
    print(
        json.dumps({"run_hash": result["run_hash"], "freeze_id": result["freeze_id"]})
    )
