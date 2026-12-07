"""P3 factory and artifact writer for new FAST/STANDARD experiments.

Historical v1.0 runners stay byte-for-byte unchanged for provenance.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from .baselines import (
    NumericSchemaGuard,
    binary_smoke_metrics,
    probability_distribution,
    weekly_binary_metrics,
)
from .compute import atomic_json, sha256_file
from .p3 import P3OptimalWoE, TimedLogisticRegression
from .woe_selection import TrainWoESelector


def build_p3_pipeline(
    names: list[str],
    p3_config: dict,
    profile: dict,
    *,
    seed: int,
    selected: bool = False,
) -> Pipeline:
    """Use existing fitted classes and profile parameters; no fitting here."""
    max_iter = profile.get("logistic_max_iter")
    if (
        not names
        or len(names) != len(set(names))
        or type(max_iter) is not int
        or max_iter < 1
        or type(seed) is not int
    ):
        raise ValueError("Invalid P3 profile, seed or ordered inputs")
    steps = [
        ("schema", NumericSchemaGuard(tuple(names))),
        ("binning", P3OptimalWoE(tuple(names), p3_config)),
    ]
    if selected:
        steps.append(
            ("selection", TrainWoESelector(tuple(f"woe__{name}" for name in names)))
        )
    steps.append(
        (
            "classifier",
            TimedLogisticRegression(
                max_iter=max_iter, random_state=seed, class_weight=None
            ),
        )
    )
    return Pipeline(steps)


def p3_diagnostics(
    model: Pipeline,
    *,
    fit_warnings: list[warnings.WarningMessage] | None = None,
    selection_plan: dict | None = None,
) -> dict:
    """Common fitted diagnostics, preserving historical field names and order."""
    if list(model.named_steps) not in (
        ["schema", "binning", "classifier"],
        ["schema", "binning", "selection", "classifier"],
    ):
        raise ValueError("Unexpected P3 pipeline steps")
    binning = model.named_steps["binning"]
    classifier = model.named_steps["classifier"]
    if classifier.classes_.tolist() != [0, 1]:
        raise ValueError("P3 bad-class mapping differs")
    selected = model.named_steps.get("selection")
    output_names = (
        list(selected.selected_names_)
        if selected is not None
        else binning.get_feature_names_out().tolist()
    )
    if selected is not None and selection_plan is not None:
        if list(selected.selected_names_) != selection_plan["selected_names"]:
            raise ValueError("Frozen Train selection plan differs")
    caught = fit_warnings or []
    result = {
        "input_feature_count": len(binning.names),
        "output_feature_count": len(output_names),
        "output_feature_names": output_names,
        "lineage": {name: binning.lineage_[name] for name in output_names},
        "binning_diagnostics": binning.tables_,
        "coefficients": {
            "intercept": float(classifier.intercept_[0]),
            "by_feature": dict(
                zip(output_names, classifier.coef_[0].tolist(), strict=True)
            ),
        },
        "convergence": {
            "n_iter": int(classifier.n_iter_[0]),
            "max_iter": classifier.max_iter,
            "warning": any(issubclass(w.category, ConvergenceWarning) for w in caught),
        },
        "estimator_params": classifier.get_params(deep=False),
        "fit_warnings": [
            {"category": w.category.__name__, "message": str(w.message)} for w in caught
        ],
    }
    if selected is not None:
        result["selection_plan_hash"] = (
            selection_plan["plan_hash"] if selection_plan else None
        )
        result["selection_excluded"] = (
            selection_plan["excluded"] if selection_plan else selected.excluded_
        )
    return result


def p3_trial_complete(
    directory: Path, model_id: str, run_hash: str, depth: str
) -> bool:
    """Retain FAST model-only and STANDARD model-plus-predictions resume rules."""
    if depth not in {"FAST", "STANDARD"}:
        raise ValueError("Unknown P3 depth")
    path = directory / f"{model_id}.json"
    model = directory / f"{model_id}.joblib"
    if not path.is_file() or not model.is_file():
        return False
    record = json.loads(path.read_text(encoding="utf-8"))
    if (
        record.get("complete") is not True
        or record.get("run_hash") != run_hash
        or record.get("model_sha256") != sha256_file(model)
    ):
        return False
    if depth == "FAST":
        return True
    return all(
        (directory / f"{model_id}.{split}_predictions.parquet").is_file()
        and record.get("prediction_sha256", {}).get(split)
        == sha256_file(directory / f"{model_id}.{split}_predictions.parquet")
        for split in ("train", "validation")
    )


def write_p3_trial(
    directory: Path,
    model_id: str,
    run_hash: str,
    depth: str,
    model: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    train_week: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
    validation_week: pd.Series,
    *,
    fit_warnings: list[warnings.WarningMessage] | None = None,
    selection_plan: dict | None = None,
) -> dict:
    """Save one already fitted model and profile-specific predictions/diagnostics."""
    if depth not in {"FAST", "STANDARD"}:
        raise ValueError("Unknown P3 depth")
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / f"{model_id}.json").exists():
        raise FileExistsError("P3 trial already exists; use p3_trial_complete")
    diagnostics = p3_diagnostics(
        model, fit_warnings=fit_warnings, selection_plan=selection_plan
    )
    if "selection" in model.named_steps and selection_plan is None:
        raise ValueError("Selected P3 trial requires a frozen Train selection plan")
    validation_probability = model.predict_proba(x_validation)[:, 1]
    train_probability = (
        model.predict_proba(x_train)[:, 1] if depth == "STANDARD" else None
    )
    temp = directory / f"{model_id}.joblib.tmp"
    joblib.dump(model, temp, compress=3)
    reloaded = joblib.load(temp)
    np.testing.assert_allclose(
        reloaded.predict_proba(x_validation.head(10))[:, 1],
        validation_probability[:10],
        rtol=0,
        atol=1e-12,
    )
    model_path = directory / f"{model_id}.joblib"
    temp.replace(model_path)
    result = {
        "complete": True,
        "model_id": model_id,
        "depth": depth,
        "run_hash": run_hash,
        "model_sha256": sha256_file(model_path),
        "model_bytes": model_path.stat().st_size,
        "validation": binary_smoke_metrics(y_validation, validation_probability),
        **diagnostics,
    }
    if depth == "STANDARD":
        result["prediction_sha256"] = {}
        result["prediction_bytes"] = {}
        for split, labels, weeks, scores in (
            ("train", y_train, train_week, train_probability),
            ("validation", y_validation, validation_week, validation_probability),
        ):
            path = directory / f"{model_id}.{split}_predictions.parquet"
            tmp = path.with_suffix(".parquet.tmp")
            pd.DataFrame(
                {
                    "row_index": np.arange(len(labels), dtype=np.int64),
                    "WEEK_NUM": weeks.to_numpy(),
                    "target": labels.to_numpy(),
                    "probability_bad": scores,
                }
            ).to_parquet(tmp, index=False)
            tmp.replace(path)
            result["prediction_sha256"][split] = sha256_file(path)
            result["prediction_bytes"][split] = path.stat().st_size
        result["train_metrics"] = binary_smoke_metrics(y_train, train_probability)
        result["weekly_validation"] = weekly_binary_metrics(
            validation_week, y_validation, validation_probability
        )
        result["probability_distribution"] = {
            "train": probability_distribution(train_probability),
            "validation": probability_distribution(validation_probability),
        }
    atomic_json(directory / f"{model_id}.json", result)
    return result
