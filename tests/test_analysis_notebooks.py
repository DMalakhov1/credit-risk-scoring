"""Publication-safe structural checks for the v1.1 analysis layer."""

import json
from pathlib import Path

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks/analysis_v1_1"


def test_source_notebooks_are_clean_and_complete():
    paths = sorted(NOTEBOOKS.glob("[0-9][0-9]_*.ipynb"))
    assert [int(path.name[:2]) for path in paths] == list(range(1, 12))
    for path in paths:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cells = notebook["cells"]
        assert notebook["nbformat"] == 4
        assert sum(cell["cell_type"] == "code" for cell in cells) >= 3
        assert sum(cell["cell_type"] == "markdown" for cell in cells) >= 3
        assert all(
            cell.get("outputs", []) == [] and cell.get("execution_count") is None
            for cell in cells
            if cell["cell_type"] == "code"
        )
        assert all(not cell.get("attachments") for cell in cells)
        source = "\n".join("".join(cell["source"]) for cell in cells)
        if 3 <= int(path.name[:2]) <= 10:
            assert "Синтетич" in source
        assert "Огранич" in source or "огранич" in source
        assert "verified_data()" in source


def test_executor_writes_only_to_ignored_dist():
    executor = (
        Path(__file__).resolve().parents[1] / "scripts/execute_analysis_notebooks.py"
    ).read_text(encoding="utf-8")
    assert 'root / "dist/analysis_v1_1/executed"' in executor
    assert 'root / "notebooks/analysis_v1_1"' in executor
