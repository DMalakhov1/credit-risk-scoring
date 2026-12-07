"""Read-only research reporting from verified local frozen artifacts."""

# ruff: noqa: E501  # Long, generated Markdown prose is kept as single source strings.

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .compute import atomic_json, sha256_file
from .oot_validation import FREEZE_ID
from .provenance import verify_historical_v1

OOT_RUN = "4c8b46e11d16b596"
STANDARD_RUNS = {
    "M00": "data/processed/baseline_standard/167b23af691a1527",
    "M01": "data/processed/baseline_standard/167b23af691a1527",
    "M02": "data/processed/baseline_standard/167b23af691a1527",
    "M03": "data/processed/p3_standard/0c9ece194f8f25e2",
    "M04": "data/processed/p3_standard/0c9ece194f8f25e2",
    "M05": "data/processed/boosting_standard/d595ca03bc741033",
    "M07": "data/processed/boosting_standard/d595ca03bc741033",
}


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_report_data(root: Path) -> dict:
    """Verify frozen, OOT and auxiliary lineage before loading report inputs."""
    root = root.resolve()
    verified = verify_historical_v1(root)
    freeze = verified["freeze"]
    oot_dir = root / "data/processed/oot_validation" / OOT_RUN
    oot = verified["oot"]
    p3_dir = root / STANDARD_RUNS["M04"]
    return {
        "root": root,
        "freeze": freeze,
        "oot": oot,
        "historical_provenance": verified,
        "oot_dir": oot_dir,
        "standard": {
            model: _json(root / directory / f"{model}.json")
            for model, directory in STANDARD_RUNS.items()
        },
        "models": {
            model: _json(oot_dir / f"{model}.json") for model in ("M04", "M05", "M07")
        },
        "calibration": {
            model: _json(
                root / "data/processed/calibration_standard" / run / f"{model}.json"
            )
            for model, run in (
                ("M04", "42f1d4e6d06f8404"),
                ("M05", "ce39ee65345d4ab2"),
                ("M07", "35ed258b24770729"),
            )
        },
        "selection": _json(p3_dir / "selection_plan.json"),
        "scorecard": _json(p3_dir / "M04.scorecard.json"),
        "bootstrap": _json(oot_dir / "bootstrap_gini.json"),
        "monitoring": _json(oot_dir / "monitoring.json"),
        "policies": _json(oot_dir / "policies.json"),
        "comparison": _json(oot_dir / "champion_challenger.json"),
        "registry": pd.read_csv(root / "data/processed/04_feature_registry.csv"),
        "dictionary": pd.read_csv(root / "configs/feature_dictionary.csv"),
        "derived_spec": pd.read_csv(
            root / "data/processed/04_derived_feature_spec.csv"
        ),
    }


def _table(headers: list[str], rows: list[list[object]]) -> str:
    def cell(value: object) -> str:
        return str(value).replace("|", "/").replace("\n", " ")

    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(cell(value) for value in row) + " |" for row in rows),
        ]
    )


def _number(value: float | None, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def report_conclusions(data: dict) -> dict[str, str]:
    """Build conditional release prose from verified frozen comparison objects."""
    metrics = {
        m: row["calibrated_metrics"]["gini"] for m, row in data["models"].items()
    }
    boosters = all(metrics[m] > metrics["M04"] for m in ("M05", "M07"))
    pair = data["bootstrap"]["pairs"]["M05_minus_M07"]
    includes_zero = pair["ci_low"] <= 0 <= pair["ci_high"]
    failed = [
        m
        for m, row in data["policies"]["base_policies"].items()
        if not row["risk_appetite_met"]
    ]
    drift = any(
        r["feature"] == "days180_256L" and r["status"] != "Green"
        for r in data["monitoring"]["factors"]
    )
    return {
        "ranking": "Both boosters have higher OOT Gini than M04 within this study."
        if boosters
        else "The two boosters do not both exceed M04 on OOT Gini.",
        "ci": "The paired M05–M07 Gini CI contains zero."
        if includes_zero
        else "The paired M05–M07 Gini CI excludes zero; uncertainty remains conditional on fixed models.",
        "policy": f"Frozen base policies breaching their expected approved bad-rate appetite on OOT: {', '.join(failed)}."
        if failed
        else "All frozen base policies meet their expected approved bad-rate appetite on OOT.",
        "drift": "Investigate the distribution, missingness and upstream provenance of `days180_256L`."
        if drift
        else "No non-Green `days180_256L` CSI signal is present in these inputs.",
    }


def validation_report(data: dict) -> str:
    models = data["models"]
    oot = data["oot"]
    standard = data["standard"]
    bootstrap = data["bootstrap"]["pairs"]
    val_rows = [
        [
            model,
            _number(result["validation"]["gini"]),
            _number(result["validation"]["brier"]),
            _number(result["validation"]["log_loss"]),
        ]
        for model, result in standard.items()
    ]
    oot_rows = []
    for model, result in models.items():
        metric = result["calibrated_metrics"]
        line = result["calibrated_calibration_line"]
        oot_rows.append(
            [
                model,
                _number(metric["roc_auc"]),
                _number(metric["gini"]),
                _number(metric["ks"]),
                _number(metric["average_precision"]),
                _number(metric["lift_top_decile"], 3),
                _number(metric["brier"], 5),
                _number(metric["log_loss"], 5),
                _number(metric["observed_over_expected"], 3),
                _number(line["intercept"], 3),
                _number(line["slope"], 3),
            ]
        )
    ci_rows = [
        [
            pair.replace("_minus_", " − "),
            _number(value["difference"]),
            _number(value["ci_low"]),
            _number(value["ci_high"]),
        ]
        for pair, value in bootstrap.items()
    ]
    weekly_rows = [
        [
            row["model"],
            row["week"],
            _number(row["gini"], 3),
            _number(row["observed_br"], 4),
            _number(row["mean_pd"], 4),
            _number(row["observed_over_expected"], 3),
        ]
        for row in data["monitoring"]["backtesting"]
    ]
    chosen = [
        f"{model}: {result['chosen_method']}"
        for model, result in data["calibration"].items()
    ]
    return "\n".join(
        [
            "# Research validation report — fixed models",
            "",
            f"Freeze `{data['freeze']['freeze_id']}`; OOT run `{oot['run_hash']}`. All figures and tables use saved local artifacts. No model or calibrator was refit for this report.",
            "",
            "## Temporal populations",
            "",
            f"Train 50–71: {standard['M04']['train_rows']:,} rows; Validation 72–80: {standard['M04']['validation']['rows']:,}; Calibration 81–85: {sum(v['rows'] for v in data['calibration']['M04']['counts'].values()):,}; OOT 86–91: {oot['rows']:,} rows, {oot['bad']:,} bad, {oot['good']:,} good. Calibration fit was 81–83; method selection and policy development were 84–85.",
            "",
            "## Raw model Validation — development, not independent",
            "",
            _table(["Model", "Gini", "Brier", "Log Loss"], val_rows),
            "",
            "## Frozen calibration",
            "",
            "; ".join(chosen)
            + ". Methods were selected on weeks 84–85; those results are development, not an independent test.",
            "",
            "## Independent temporal OOT — calibrated PD",
            "",
            _table(
                [
                    "Model",
                    "AUC",
                    "Gini",
                    "KS",
                    "AP",
                    "Lift 10%",
                    "Brier",
                    "Log Loss",
                    "O/E",
                    "Intercept",
                    "Slope",
                ],
                oot_rows,
            ),
            "",
            f"Observed OOT bad rate: {_number(models['M04']['calibrated_metrics']['bad_rate'], 5)}. Mean PD is "
            + ", ".join(
                f"{model} {_number(result['calibrated_metrics']['mean_pd'], 5)}"
                for model, result in models.items()
            )
            + ". Calibration intercept and slope are diagnostics estimated on OOT labels; they did not change frozen probabilities.",
            "",
            "## Paired Gini differences, 95% percentile bootstrap",
            "",
            _table(["Pair", "Difference", "CI low", "CI high"], ci_rows),
            "",
            "1,000 paired row draws, seed 42. Intervals condition on fixed models; they do not fully capture temporal dependence, model selection or retraining uncertainty. The M05–M07 interval contains zero.",
            "",
            "## Weekly OOT backtesting",
            "",
            _table(
                ["Model", "Week", "Gini", "Observed BR", "Mean PD", "O/E"], weekly_rows
            ),
            "",
            "CAP and tie-aware decile data are saved in each model JSON. Train-fixed PSI/CSI and scenario policies are described in the risk committee report. OOT was used only for evaluation; no selection rule or cut-off was changed afterward.",
            "",
            "## Research limitations",
            "",
            "Target horizon and maturity, decision-time availability, upstream leakage, sample representativeness and source publication rights remain unresolved. The approved chronological split has no gap. These results do not establish production readiness or regulatory validation.",
            "",
        ]
    )


def risk_committee_report(data: dict) -> str:
    policies = data["policies"]["base_policies"]
    axes = data["comparison"]["axes"]
    claims = report_conclusions(data)
    alert_rows = [
        row for row in data["monitoring"]["factors"] if row["status"] != "Green"
    ]
    policy_rows = [
        [
            model,
            _number(row["cutoff"], 6),
            f"{100 * row['approval_rate']:.2f}%",
            f"{100 * row['observed_approved_br']:.3f}%",
            f"{100 * row['expected_approved_br']:.3f}%",
            _number(row["expected_loss"], 1),
            _number(row["expected_profit"], 1),
            "YES" if row["risk_appetite_met"] else "NO",
        ]
        for model, row in policies.items()
    ]
    alert_table = _table(
        ["Week", "Factor", "CSI", "Level"],
        [
            [row["week"], row["feature"], _number(row["csi"], 3), row["status"]]
            for row in alert_rows
        ],
    )
    return "\n".join(
        [
            "# Research risk committee brief",
            "",
            f"Freeze `{data['freeze']['freeze_id']}`; OOT `{data['oot']['run_hash']}`. This is retrospective research, not a deployment approval.",
            "",
            "## Decision points",
            "",
            f"- {claims['ranking']} {claims['ci']}",
            f"- Frozen five-axis Pareto front: {', '.join(data['comparison']['pareto_front'])}. No automatic Champion is assigned.",
            f"- {claims['policy']} Preserve cut-offs; any revision needs a new development process and an independent holdout.",
            "- Unit-EAD profit and loss are scenarios. Conditional realised outcomes use labels available in this selected sample, not observed bank profit.",
            "",
            "## Frozen base policy on OOT",
            "",
            _table(
                [
                    "Model",
                    "Cut-off",
                    "Approval",
                    "Observed BR",
                    "Expected BR",
                    "EL",
                    "Expected profit",
                    "Appetite met",
                ],
                policy_rows,
            ),
            "",
            "## Drift signals",
            "",
            "Full-period calibrated PD PSI values: "
            + ", ".join(
                f"{model} {_number(value['pd_psi'], 4)}"
                for model, value in axes.items()
            )
            + ". PSI alone does not establish model deterioration.",
            "",
            alert_table,
            "",
            f"{claims['drift']} Target-dependent weekly backtesting is retrospective because target maturity is unknown.",
            "",
            "## Recommendations",
            "",
            f"1. Do not deploy from this research alone. {claims['policy']}",
            f"2. {claims['drift']} Check origin and decision-time availability of all predictors; confirm target definition and maturity.",
            "3. Keep M05 and M07 as research challengers with separate ranking, calibration, stability, economy and interpretability evidence. Do not select a Champion from this holdout alone.",
            "4. If models or policy rules change, require a new independent temporal test. Confirm source rights before publishing derived results or visuals.",
            "",
        ]
    )


def model_card(data: dict) -> str:
    names = data["freeze"]["input_schema"]
    registry = data["registry"].set_index("feature_name")
    dictionary = data["dictionary"].set_index("feature_name")
    derived = data["derived_spec"].set_index("feature_name")
    factor_rows = [
        [
            name,
            (
                dictionary.loc[name, "economic_meaning"]
                if name in dictionary.index
                else derived.loc[name, "economic_rationale"]
            ),
            (
                registry.loc[name, "research_status"]
                if name in registry.index
                else "derived research_eligible"
            ),
            (
                registry.loc[name, "point_in_time_verified"]
                if name in registry.index
                else False
            ),
        ]
        for name in names
    ]
    findings = (
        " ".join(report_conclusions(data).values())
        + " No Champion is appointed. See the validation and risk committee reports for values and intervals."
        if all(key in data for key in ("models", "bootstrap", "policies", "monitoring"))
        else "Findings require verified model, bootstrap, policy and monitoring artifacts."
    )
    return "\n".join(
        [
            "# Model card — retrospective credit-risk research",
            "",
            f"Frozen candidates: M04 scorecard with Platt, M05 CatBoost with Isotonic, M07 XGBoost with Isotonic. Freeze `{data['freeze']['freeze_id']}`; OOT `{data['oot']['run_hash']}`.",
            "",
            "## Intended use and exclusions",
            "",
            "Use for local retrospective comparison and education. Do not use for live credit decisions, pricing, IFRS 9, regulatory validation or claims of production eligibility.",
            "",
            "## Data and evaluation",
            "",
            "One processed Home Credit Parquet source; 23 numeric research-eligible predictors. Train weeks 50–71, Validation 72–80, calibration fit 81–83, method/policy development 84–85, untouched until freeze OOT 86–91. All three bundles use the same OOT rows. Raw score (M04), raw PD and calibrated PD are distinct outputs.",
            "",
            "## Input feature registry",
            "",
            _table(
                ["Feature", "Economic meaning", "Research status", "PIT verified"],
                factor_rows,
            ),
            "",
            "The feature registry and dictionary are local source documents. Research eligibility is not proof of decision-time availability. Four inputs are derived from approved raw predictors; preprocessing and selection were fitted on Train only.",
            "",
            "## Key findings",
            "",
            findings,
            "",
            "## Limitations and controls",
            "",
            "Unknown target horizon/maturity, point-in-time availability and upstream leakage; zero split gap; uncertain sample representativeness; transformed money/DPD; selection bias; no verified publication rights for derived artifacts. These block production-readiness claims. OOT was used only after freeze; no tuning or fit followed it.",
            "",
        ]
    )


def methodology(data: dict) -> str:
    config = data["freeze"]["config"]
    base = config["policy"]["base"]
    return "\n".join(
        [
            "# Research methodology v1.0",
            "",
            f"Immutable pre-OOT freeze `{data['freeze']['freeze_id']}` and evaluation run `{data['oot']['run_hash']}`. This document is generated from verified local artifacts.",
            "",
            "## Split and lineage",
            "",
            "Chronological WEEK_NUM: Train 50–71, Validation 72–80, calibration fit 81–83, calibration selection and policy development 84–85, OOT 86–91. Gap=0 is an accepted research limitation. One processed Parquet source was projected with the same SQL; source values/NULL and four derived formulas were audited. The 23-factor whitelist excludes target, IDs, time and review/exclude fields.",
            "",
            "## Modeling and scorecard",
            "",
            "M00 prior, M01/M02 logistic baselines, M03 full WoE, M04 Train-selected WoE scorecard, M05 CatBoost and M07 XGBoost were fitted on full Train only. M05/M07 early stopping used Validation. M04 retained 21 WoE factors after two exact-duplicate exclusions. Scorecard uses 600 points at Good:Bad odds 20:1 and PDO 50; higher score means lower bad PD. WoE = ln(Good distribution / Bad distribution). The unrounded score can be inverted to raw PD; calibrated PD is separate.",
            "",
            "## Calibration and independent assessment",
            "",
            "Raw, Platt-on-logit and Isotonic were compared on weeks 84–85 after fitting calibrators only on 81–83. PD clipping is [1e-6, 1−1e-6]. Selection minimized Log Loss with absolute tie tolerance 0.0001 and simplicity order Raw, Platt, Isotonic. The chosen calibrators were frozen without refit. OOT reports ranking, calibration and weekly metrics separately. Paired Gini CI uses 1,000 row bootstrap samples with seed 42; it conditions on fixed models and incompletely captures temporal dependence and selection.",
            "",
            "## Monitoring and policy",
            "",
            f"PSI/CSI bins and reference proportions were fitted on Train, with missing and four specified `-1` DPD states separate; zero counts use {config['monitoring']['psi_count_smoothing']} smoothing. Green/Amber/Red thresholds are {config['monitoring']['green_amber']}/{config['monitoring']['amber_red']} heuristics. Immediate drift is separate from target-dependent retrospective backtesting.",
            "",
            f"APPROVE if calibrated PD ≤ frozen cut-off. Base scenario: EAD={config['policy']['ead']}, LGD={base['lgd']}, margin={base['margin']}, costs={base['costs']}, expected approved BR appetite={base['risk_appetite_expected_br']}. Expected loss = PD × LGD × EAD; unit expected profit = EAD × [(1−PD) × margin − PD × LGD] − costs. Cut-offs were selected on development and applied unchanged to OOT, including whole Isotonic tie groups. Equal-volume fractional tie diagnostics are not executable policies.",
            "",
            "## Frozen comparison rule and limitations",
            "",
            "Report Gini, Log Loss, absolute O/E error, full-period PD PSI and base-scenario expected profit on the same OOT rows. Use exact Pareto dominance in the frozen directions; review scorecard points/WoE versus tree feature importance separately. No weighted aggregate, automatic Champion or post-OOT tuning. Economics are unit-EAD scenarios, not bank profit; labels cover a selected population. Unknown target maturity, source/PIT availability and publication rights remain unresolved. Production readiness is not established.",
            "",
        ]
    )


def generate_reports(root: Path) -> dict:
    """Regenerate local prose and figures without fitting or modifying frozen files."""
    data = load_report_data(root)
    root = data["root"]
    outputs = {
        "reports/validation_report.md": validation_report(data),
        "reports/risk_committee_report.md": risk_committee_report(data),
        "docs/model_card.md": model_card(data),
        "docs/methodology.md": methodology(data),
    }
    for name, content in outputs.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    from .report_plots import make_figures

    figures = make_figures(data, root / "reports/figures")
    manifest = {
        "freeze_id": FREEZE_ID,
        "oot_run": OOT_RUN,
        "source_manifest_sha256": sha256_file(data["oot_dir"] / "manifest.json"),
        "files_sha256": {
            name: sha256_file(root / name) for name in [*outputs, *figures]
        },
    }
    atomic_json(root / "reports/report_manifest.json", manifest)
    return manifest


def load_verified_report_manifest(root: Path, data: dict | None = None) -> dict | None:
    """Use generated figures only when every file still matches its manifest."""
    root = root.resolve()
    path = root / "reports/report_manifest.json"
    if not path.exists():
        return None
    result = _json(path)
    if (
        result.get("freeze_id") != FREEZE_ID
        or result.get("oot_run") != OOT_RUN
        or result.get("source_manifest_sha256")
        != sha256_file(
            root / "data/processed/oot_validation" / OOT_RUN / "manifest.json"
        )
        or any(
            sha256_file(root / name) != digest
            for name, digest in result["files_sha256"].items()
        )
    ):
        raise ValueError("Generated report or figure hash differs")
    if data is not None and data["freeze"]["freeze_id"] != result["freeze_id"]:
        raise ValueError("Report manifest freeze differs")
    return result
