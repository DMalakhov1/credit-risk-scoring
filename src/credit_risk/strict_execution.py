"""Small scoring boundary for new runs with externally anchored provenance."""

from pathlib import Path

import pandas as pd

from .provenance import verify_strict_preflight


def score_verified_run(
    root: Path, manifest_path: Path, trusted_sha256: str, model_id: str
) -> pd.DataFrame:
    """Authenticate all dependencies before opening evaluation rows or a bundle."""
    checked = verify_strict_preflight(
        root, manifest_path, trusted_sha256=trusted_sha256
    )
    bundle = checked.load_bundle(model_id)
    rows = checked.read_evaluation()
    names = checked.claims["input_schema"]
    pd_bad = bundle.predict_proba(rows[names])[:, 1]
    return pd.DataFrame(
        {"case_id": rows.case_id, "method": bundle.method, "pd_bad": pd_bad}
    )
