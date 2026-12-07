"""Build and verify a continuous PDO scorecard from the saved M04."""

import json
from pathlib import Path

from credit_risk.scorecard import build_scorecard

if __name__ == "__main__":
    print(json.dumps(build_scorecard(Path(__file__).resolve().parents[1]), indent=2))
