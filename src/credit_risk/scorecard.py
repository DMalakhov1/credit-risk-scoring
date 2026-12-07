"""Research scorecard arithmetic for a saved WoE logistic Pipeline."""

from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from .compute import atomic_json, sha256_file
from .temporal_marts import research_predictors

M04_RUN = "0c9ece194f8f25e2"


def score_scale(
    base_score: float = 600, base_good_bad_odds: float = 20, pdo: float = 50
) -> tuple[float, float]:
    if base_good_bad_odds <= 0 or pdo <= 0:
        raise ValueError("Positive base odds and PDO are required")
    factor = pdo / math.log(2)
    offset = base_score - factor * math.log(base_good_bad_odds)
    return factor, offset


def probability_from_score(scores, *, factor: float, offset: float) -> np.ndarray:
    return expit((offset - np.asarray(scores, dtype=float)) / factor)


def score_samples(
    model, x: pd.DataFrame, *, factor: float, offset: float
) -> np.ndarray:
    transformed = model[:-1].transform(x)
    classifier = model.named_steps["classifier"]
    log_odds_bad = (
        classifier.intercept_[0]
        + transformed.to_numpy(dtype=float) @ classifier.coef_[0]
    )
    return offset - factor * log_odds_bad


def build_scorecard(root: Path) -> dict:
    import json

    root = root.resolve()
    directory = root / "data/processed/p3_standard" / M04_RUN
    result = json.loads((directory / "M04.json").read_text(encoding="utf-8"))
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    model_path = directory / "M04.joblib"
    if (
        result["model_id"] != "M04"
        or result["model_sha256"] != sha256_file(model_path)
        or result["run_hash"] != manifest["run_hash"]
    ):
        raise ValueError("Saved M04 identity differs")
    model = joblib.load(model_path)
    names = research_predictors(root)
    if manifest["feature_names"] != names or len(result["output_feature_names"]) != 21:
        raise ValueError("M04 input or selected schema differs")
    factor, offset = score_scale()
    classifier = model.named_steps["classifier"]
    output_names = result["output_feature_names"]
    base_points = offset - factor * float(classifier.intercept_[0])
    bins = {}
    for name, coefficient in zip(output_names, classifier.coef_[0], strict=True):
        source = name.removeprefix("woe__")
        bins[source] = [
            {
                "bin": row["bin"],
                "lower_bound": row["lower_bound"],
                "upper_bound": row["upper_bound"],
                "count_train": row["count"],
                "woe": row["woe"],
                "points": float(-factor * coefficient * row["woe"]),
            }
            for row in result["binning_diagnostics"][source]["rows"]
        ]
    x = pd.read_parquet(
        root / "data/processed/feature_mart_validation.parquet", columns=names
    )
    saved_probability = pd.read_parquet(
        directory / "M04.validation_predictions.parquet", columns=["probability_bad"]
    )["probability_bad"].to_numpy()
    scores = score_samples(model, x, factor=factor, offset=offset)
    reconstructed = probability_from_score(scores, factor=factor, offset=offset)
    transformed = model[:-1].transform(x.head(100))
    point_sum = np.full(len(transformed), base_points, dtype=float)
    for output_name in output_names:
        source = output_name.removeprefix("woe__")
        lookup = {row["woe"]: row["points"] for row in bins[source]}
        points = transformed[output_name].map(lookup).to_numpy(dtype=float)
        if not np.isfinite(points).all():
            raise ValueError(f"Unknown scorecard bin for {source}")
        point_sum += points
    bin_sum_error = float(np.max(np.abs(point_sum - scores[:100])))
    if (
        len(scores) != 80614
        or not np.allclose(reconstructed, saved_probability, rtol=0, atol=1e-12)
        or bin_sum_error > 1e-10
    ):
        raise ValueError("Scorecard does not reproduce saved M04 probabilities")
    payload = {
        "model_id": "M04",
        "run_hash": result["run_hash"],
        "model_sha256": result["model_sha256"],
        "source_code_sha256": sha256_file(root / "src/credit_risk/scorecard.py"),
        "base_score": 600,
        "base_good_bad_odds": 20,
        "pdo": 50,
        "factor": factor,
        "offset": offset,
        "base_points": base_points,
        "selected_feature_names": output_names,
        "lineage": result["lineage"],
        "bin_points": bins,
        "validation_rows_verified": len(scores),
        "max_abs_probability_error": float(
            np.max(np.abs(reconstructed - saved_probability))
        ),
        "max_abs_bin_sum_error_first_100": bin_sum_error,
        "score_min": float(np.min(scores)),
        "score_max": float(np.max(scores)),
        "score_mean": float(np.mean(scores)),
        "note": "Continuous research score; per-bin points are not rounded",
    }
    atomic_json(directory / "M04.scorecard.json", payload)
    return {
        "path": str(directory / "M04.scorecard.json"),
        "max_abs_probability_error": payload["max_abs_probability_error"],
    }
