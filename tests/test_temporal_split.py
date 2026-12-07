"""Boundary cases for chronological whole-week allocation."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from credit_risk.data_audit import nonchronological_week_boundaries
from credit_risk.temporal_split import save_split_metadata, select_week_cuts


def test_select_week_cuts_is_deterministic_and_preserves_four_groups() -> None:
    counts = [10] * 20
    expected = (12, 15, 17)
    assert select_week_cuts(counts) == expected
    assert select_week_cuts(list(counts)) == expected
    assert 0 < expected[0] < expected[1] < expected[2] < len(counts)


def test_select_week_cuts_uses_row_counts_and_earlier_tie() -> None:
    assert select_week_cuts([8, 2, 1, 1, 1, 1, 1, 1]) == (2, 4, 6)
    assert select_week_cuts([1] * 10) == (6, 7, 8)


@pytest.mark.parametrize("counts", [[1, 1, 1], [1, 0, 1, 1], [1, -1, 1, 1]])
def test_select_week_cuts_rejects_insufficient_or_empty_weeks(
    counts: list[int],
) -> None:
    with pytest.raises(ValueError):
        select_week_cuts(counts)


def test_select_week_cuts_rejects_invalid_proportions() -> None:
    with pytest.raises(ValueError):
        select_week_cuts([1] * 8, (0.6, 0.15, 0.1, 0.1))
    with pytest.raises(ValueError):
        select_week_cuts([1] * 8, (0.6, 0.25, 0.15))


def test_shared_week_guard_rejects_same_day_boundary() -> None:
    dates = pd.Series(pd.to_datetime(["2023-01-03", "2023-01-03"]))
    weeks = pd.Series([50, 51])
    assert nonchronological_week_boundaries(dates, weeks) == 1


def test_synthetic_metadata_cannot_overwrite_real_or_existing_file(tmp_path) -> None:
    real_path = save_split_metadata({"source": "real", "value": "real"}, tmp_path)
    synthetic_path = save_split_metadata(
        {"source": "synthetic", "value": "synthetic"}, tmp_path
    )
    assert real_path != synthetic_path
    with pytest.raises(FileExistsError):
        save_split_metadata({"source": "synthetic", "value": "changed"}, tmp_path)
    assert json.loads(real_path.read_text())["value"] == "real"


def test_real_notebook_loads_only_split_columns(tmp_path, monkeypatch) -> None:
    notebook_path = (
        Path(__file__).resolve().parents[1] / "notebooks/02_temporal_split.ipynb"
    )
    notebook = json.loads(notebook_path.read_text())
    source = "".join(notebook["cells"][3]["source"])
    assert 'DATA_SOURCE = "real"' in source
    assert "TERMS_CONFIRMED = True" in source
    assert "DATA_AUDIT_APPROVED = True" in source
    parquet_path = tmp_path / "data/raw/home_credit_processed.parquet"
    parquet_path.parent.mkdir(parents=True)
    parquet_path.write_bytes(b"synthetic test bytes")
    seen = []

    def fake_read_parquet(path, *, columns):
        seen.append((path, columns))
        return pd.DataFrame(columns=columns)

    monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)
    namespace = {"pd": pd, "hashlib": hashlib, "project_root": tmp_path}
    exec(source, namespace)
    assert seen == [(parquet_path, ["case_id", "date_decision", "MONTH", "WEEK_NUM"])]
    assert (
        namespace["source_sha256"]
        == hashlib.sha256(b"synthetic test bytes").hexdigest()
    )
