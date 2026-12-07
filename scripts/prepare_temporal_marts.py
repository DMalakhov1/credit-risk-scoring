"""Build local Validation and Calibration research marts; OOT remains closed."""

from pathlib import Path

from credit_risk.temporal_marts import prepare_development_marts


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    source = root / "data/raw/home_credit_processed.parquet"
    print(prepare_development_marts(root, source))


if __name__ == "__main__":
    main()
