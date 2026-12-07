"""Materialize and audit the frozen research OOT period 86–91."""

import json
from pathlib import Path

from credit_risk.temporal_marts import prepare_oot_mart

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    source_path = project_root / "data/raw/home_credit_processed.parquet"
    result = prepare_oot_mart(project_root, source_path)
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("rows", "weeks", "bad", "good", "overlap_with_development")
            }
        )
    )
