"""Guardrails for the Train-only feature design notebook."""

import json
from pathlib import Path

import yaml

NOTEBOOK_PATH = (
    Path(__file__).resolve().parents[1] / "notebooks/04_feature_engineering.ipynb"
)


def _notebook():
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def test_notebook_source_is_clean_and_uses_approved_train_loader() -> None:
    notebook = _notebook()
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    source = "\n".join("".join(cell["source"]) for cell in code)
    assert code
    assert all(cell["execution_count"] is None and not cell["outputs"] for cell in code)
    assert "load_approved_train(con, parquet_path, metadata, source_sha256)" in source
    assert "TRAIN_SQL" in source
    assert "pd.read_parquet(" not in source
    assert "fit(" not in source
    assert "WoE" not in source


def test_feature_assessment_keeps_sensitive_age_and_duplicate_out() -> None:
    root = NOTEBOOK_PATH.parents[1]
    decisions = yaml.safe_load(
        (root / "configs/research_metadata_v1.yaml").read_text(encoding="utf-8")
    )["assessments"]
    for name in ["sex_738L", "age", "familystate_447L", "days360_512L"]:
        assert decisions[name]["status"] == "exclude"
        assert decisions[name]["research_status"] == "exclude"
    for name in ["maxdpdlast12m_727P", "amtinstpaidbefduel24m_4187115A"]:
        assert decisions[name]["status"] == "review"
    source = "\n".join(
        "".join(cell["source"])
        for cell in _notebook()["cells"]
        if cell["cell_type"] == "code"
    )
    assert "build_metadata(" in source
    assert "notebook04_rebuild" in source
