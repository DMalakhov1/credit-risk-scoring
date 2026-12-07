"""The comparison notebook only reads saved results."""

import json
from pathlib import Path


def test_comparison_notebook_is_read_only() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "notebooks/06_boosting_scorecard_comparison.ipynb"
    )
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code) == 2
    for cell in code:
        source = "".join(cell["source"])
        compile(source, str(path), "exec")
        assert cell["outputs"] == [] and cell["execution_count"] is None
        assert ".fit(" not in source and "run_boosting_standard" not in source
        assert "calibration" not in source.lower() and "_oot" not in source.lower()
