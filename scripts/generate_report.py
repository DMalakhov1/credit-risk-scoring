"""Generate local read-only research reports and figures from frozen artifacts."""

import json
from pathlib import Path

from credit_risk.report import generate_reports

if __name__ == "__main__":
    result = generate_reports(Path(__file__).resolve().parents[1])
    print(
        json.dumps(
            {"freeze_id": result["freeze_id"], "files": len(result["files_sha256"])}
        )
    )
