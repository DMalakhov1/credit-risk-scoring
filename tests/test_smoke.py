"""Minimal checks for the project environment and package layout."""

from importlib import import_module

import duckdb
import pandas as pd


def test_package_import() -> None:
    package = import_module("credit_risk")
    assert package.__version__ == "0.1.0"


def test_core_dependencies_import() -> None:
    for module_name in (
        "pandas",
        "numpy",
        "duckdb",
        "pyarrow",
        "scipy",
        "matplotlib",
        "seaborn",
        "yaml",
    ):
        assert import_module(module_name) is not None


def test_duckdb_query() -> None:
    with duckdb.connect(":memory:") as connection:
        result = connection.execute("SELECT 2 + 3").fetchone()
    assert result == (5,)


def test_parquet_round_trip(tmp_path) -> None:
    path = tmp_path / "sample.parquet"
    expected = pd.DataFrame({"case_id": [1, 2], "target": [0, 1]})

    expected.to_parquet(path, engine="pyarrow", index=False)
    actual = pd.read_parquet(path, engine="pyarrow")

    pd.testing.assert_frame_equal(actual, expected)
