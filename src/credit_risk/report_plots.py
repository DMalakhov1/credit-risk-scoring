"""Compact static plots from the verified research reporting bundle."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

COLORS = {"M04": "#315a86", "M05": "#db8231", "M07": "#418a70"}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 160,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "axes.titleweight": "bold",
        }
    )


def _save(fig, path: Path) -> None:
    fig.tight_layout(pad=1.5)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _temporal(data: dict, path: Path) -> None:
    root = data["root"]
    values = pd.concat(
        [
            pd.read_parquet(
                root / f"data/processed/feature_mart_{split}.parquet",
                columns=["WEEK_NUM", "target"],
            )
            for split in ("train", "validation", "calibration", "oot")
        ],
        ignore_index=True,
    )
    weekly = values.groupby("WEEK_NUM").target.agg(["size", "mean"])
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    axes[0].bar(weekly.index, weekly["size"], color="#6e8aa6")
    axes[0].set_ylabel("Applications")
    axes[1].plot(weekly.index, 100 * weekly["mean"], marker=".", color="#b15b55")
    axes[1].set_ylabel("Observed bad rate, %")
    axes[1].set_xlabel("WEEK_NUM")
    for ax in axes:
        for boundary, label in (
            (71.5, "Validation"),
            (80.5, "Calibration"),
            (85.5, "OOT"),
        ):
            ax.axvline(boundary, color="#555", ls="--", lw=0.8)
            if ax is axes[0]:
                ax.text(boundary + 0.2, ax.get_ylim()[1] * 0.92, label, fontsize=8)
    fig.suptitle("Chronological split and observed bad rate")
    _save(fig, path)


def _models(data: dict, path: Path) -> None:
    standard = data["standard"]
    names = list(standard)
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].bar(
        x, [standard[name]["validation"]["gini"] for name in names], color="#7a9ab8"
    )
    axes[0].set_xticks(x, names)
    axes[0].set_title("Raw Validation 72–80 · Gini")
    axes[0].set_ylim(0, 0.6)
    finalists = list(data["models"])
    axes[1].bar(
        finalists,
        [data["models"][name]["calibrated_metrics"]["gini"] for name in finalists],
        color=[COLORS[name] for name in finalists],
    )
    axes[1].set_title("Frozen calibrated OOT 86–91 · Gini")
    axes[1].set_ylim(0, 0.6)
    _save(fig, path)


def _features(data: dict, path: Path) -> None:
    selected = data["selection"]["after"]
    coefficients = data["standard"]["M04"]["coefficients"]["by_feature"]
    scorecard = data["scorecard"]["bin_points"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, values, title in (
        (axes[0, 0], selected["iv_smoothed"], "Train IV · selected WoE"),
        (axes[0, 1], selected["vif"], "Train VIF · selected WoE"),
        (axes[1, 0], coefficients, "M04 logistic coefficients"),
    ):
        top = sorted(values.items(), key=lambda item: abs(item[1]), reverse=True)[:10]
        ax.barh(
            [name.removeprefix("woe__") for name, _ in reversed(top)],
            [value for _, value in reversed(top)],
            color="#557eaa",
        )
        ax.set_title(title)
    name = (
        "credamount_770A" if "credamount_770A" in scorecard else next(iter(scorecard))
    )
    bins = scorecard[name]
    axes[1, 1].plot(
        range(len(bins)), [row["woe"] for row in bins], marker="o", color="#a56546"
    )
    axes[1, 1].set_xticks(range(len(bins)), [row["bin"] for row in bins], rotation=60)
    axes[1, 1].set_title(f"Train WoE bins · {name}")
    axes[1, 1].set_ylabel("ln(Good share / Bad share)")
    _save(fig, path)


def _scorecard(data: dict, path: Path) -> None:
    prediction = pd.read_parquet(
        data["oot_dir"] / "M04.predictions.parquet", columns=["raw_score"]
    )
    bins = data["scorecard"]["bin_points"]
    contributions = {
        name: max(rows, key=lambda row: row["count_train"])["points"]
        for name, rows in bins.items()
    }
    chosen = sorted(contributions.items(), key=lambda item: abs(item[1]), reverse=True)[
        :12
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(prediction.raw_score, bins=45, color=COLORS["M04"], alpha=0.8)
    axes[0].set_title("M04 raw score distribution · OOT")
    axes[0].set_xlabel("Raw score points; higher means lower PD")
    axes[1].barh(
        [name for name, _ in reversed(chosen)],
        [points for _, points in reversed(chosen)],
        color="#799a8a",
    )
    axes[1].set_title("Synthetic representative-bin point contributions")
    axes[1].set_xlabel("Points, excluding base points")
    _save(fig, path)


def _ranking(data: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for model, result in data["models"].items():
        prediction = pd.read_parquet(
            data["oot_dir"] / f"{model}.predictions.parquet",
            columns=["target", "calibrated_pd"],
        )
        y = prediction.target.to_numpy()
        p = prediction.calibrated_pd.to_numpy()
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        axes[0, 0].plot(fpr, tpr, label=model, color=COLORS[model])
        axes[0, 1].plot(recall, precision, label=model, color=COLORS[model])
        cap = result["cap_deciles"]["cap"]
        axes[1, 0].plot(
            cap["population_share"],
            cap["bad_capture"],
            label=model,
            color=COLORS[model],
        )
        deciles = sorted(
            result["cap_deciles"]["deciles"],
            key=lambda row: row["bin_low_risk_first"],
            reverse=True,
        )
        axes[1, 1].plot(
            range(1, len(deciles) + 1),
            [row["lift"] for row in deciles],
            marker="o",
            label=model,
            color=COLORS[model],
        )
    for ax, title in zip(
        axes.flat,
        ("ROC", "Precision–Recall", "CAP", "Lift by risk decile"),
        strict=True,
    ):
        ax.set_title(title)
        ax.legend()
    axes[0, 0].plot([0, 1], [0, 1], color="#999", ls="--", lw=0.8)
    axes[1, 0].plot([0, 1], [0, 1], color="#999", ls="--", lw=0.8)
    axes[1, 1].axhline(1, color="#999", ls="--", lw=0.8)
    axes[0, 0].set_xlabel("False positive rate")
    axes[0, 0].set_ylabel("True positive rate")
    axes[0, 1].set_xlabel("Recall")
    axes[0, 1].set_ylabel("Precision")
    axes[1, 0].set_xlabel("Population share, highest PD first")
    axes[1, 0].set_ylabel("Bad capture")
    axes[1, 1].set_xlabel("Risk bin, highest PD first")
    axes[1, 1].set_ylabel("Lift vs overall bad rate")
    _save(fig, path)


def _bootstrap(data: dict, path: Path) -> None:
    rows = list(data["bootstrap"]["pairs"].items())
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for index, (pair, result) in enumerate(rows):
        ax.plot(
            [result["ci_low"], result["ci_high"]], [index, index], color="#527f9d", lw=4
        )
        ax.scatter(result["difference"], index, color="#233f55", zorder=3)
    ax.axvline(0, color="#a65555", ls="--")
    ax.set_yticks(
        range(len(rows)), [pair.replace("_minus_", " − ") for pair, _ in rows]
    )
    ax.set_xlabel("Paired difference in Gini · 95% percentile CI")
    ax.set_title("Fixed-model row bootstrap, 1,000 draws")
    _save(fig, path)


def _calibration(data: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True, sharey=True)
    for ax, (model, result) in zip(axes, data["models"].items(), strict=True):
        for key, label, color in (
            ("raw_reliability", "Raw PD", "#999"),
            ("calibrated_reliability", "Frozen calibrated PD", COLORS[model]),
        ):
            rows = [row for row in result[key] if row["count"] > 0]
            ax.plot(
                [row["mean_pd"] for row in rows],
                [row["observed_br"] for row in rows],
                marker="o",
                label=label,
                color=color,
            )
        ax.plot([0, 0.2], [0, 0.2], ls="--", color="#555", lw=0.8)
        ax.set_title(model)
        ax.set_xlim(0, 0.2)
        ax.set_ylim(0, 0.2)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Observed bad rate")
    axes[1].set_xlabel("Mean predicted PD · fixed bins; point size not count")
    _save(fig, path)


def _weekly(data: dict, path: Path) -> None:
    rows = data["monitoring"]["backtesting"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for model in data["models"]:
        model_rows = [row for row in rows if row["model"] == model]
        weeks = [row["week"] for row in model_rows]
        for ax, field, scale in (
            (axes[0, 0], "gini", 1),
            (axes[0, 1], "observed_br", 100),
            (axes[1, 0], "mean_pd", 100),
            (axes[1, 1], "observed_over_expected", 1),
        ):
            ax.plot(
                weeks,
                [scale * row[field] for row in model_rows],
                marker="o",
                color=COLORS[model],
                label=model,
            )
    for ax, title in zip(
        axes.flat,
        ("Weekly Gini", "Observed BR, %", "Mean PD, %", "Observed / Expected"),
        strict=True,
    ):
        ax.set_title(title)
        ax.legend(fontsize=7)
    axes[1, 0].set_xlabel("OOT week")
    axes[1, 1].set_xlabel("OOT week")
    _save(fig, path)


def _monitoring(data: dict, path: Path) -> None:
    monitoring = data["monitoring"]
    weeks = sorted({row["week"] for row in monitoring["pd"]})
    models = list(data["models"])
    names = data["freeze"]["input_schema"]
    pd_matrix = np.array(
        [
            [
                next(
                    row["psi"]
                    for row in monitoring["pd"]
                    if row["week"] == week and row["model"] == model
                )
                for week in weeks
            ]
            for model in models
        ]
    )
    csi_matrix = np.array(
        [
            [
                next(
                    row["csi"]
                    for row in monitoring["factors"]
                    if row["week"] == week and row["feature"] == name
                )
                for week in weeks
            ]
            for name in names
        ]
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 8), gridspec_kw={"width_ratios": [1, 2]}
    )
    for ax, matrix, labels, title, vmax in (
        (axes[0], pd_matrix, models, "PD PSI vs Train", 0.02),
        (axes[1], csi_matrix, names, "Factor CSI vs Train", 0.25),
    ):
        image = ax.imshow(
            matrix,
            aspect="auto",
            cmap="YlOrRd",
            vmin=0,
            vmax=max(vmax, float(matrix.max())),
        )
        ax.set_xticks(range(len(weeks)), weeks)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_title(title)
        fig.colorbar(image, ax=ax, shrink=0.55)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                if ax is axes[0] or value >= 0.1:
                    ax.text(
                        column,
                        row,
                        f"{value:.3f}" if ax is axes[0] else f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                    )
    _save(fig, path)


def _policy(data: dict, path: Path) -> None:
    scenarios = data["policies"]["scenarios"]
    base = data["policies"]["base_policies"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for model in data["models"]:
        rows = [row for row in scenarios if row["model"] == model]
        axes[0].scatter(
            [100 * row["approval_rate"] for row in rows],
            [
                100 * row["expected_approved_br"]
                if row["expected_approved_br"] is not None
                else np.nan
                for row in rows
            ],
            color=COLORS[model],
            alpha=0.35,
            label=model,
            s=18,
        )
        axes[0].scatter(
            100 * base[model]["approval_rate"],
            100 * base[model]["expected_approved_br"],
            color=COLORS[model],
            edgecolor="black",
            s=70,
        )
    axes[0].axhline(2, color="#a44", ls="--", label="Base appetite 2%")
    axes[0].set_xlabel("Approval rate, %")
    axes[0].set_ylabel("Expected bad rate among approved, %")
    axes[0].set_title("Frozen scenario cut-offs on OOT")
    axes[0].legend(fontsize=7)
    axes[1].bar(
        list(data["models"]),
        [base[model]["expected_profit"] for model in data["models"]],
        color=[COLORS[model] for model in data["models"]],
    )
    axes[1].set_title("Base-scenario expected unit profit")
    axes[1].set_ylabel("Unit EAD · not money")
    _save(fig, path)


def _sensitivity(data: dict, path: Path) -> None:
    scenarios = data["policies"]["scenarios"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True)
    for ax, model in zip(axes, data["models"], strict=True):
        for margin in sorted({row["margin"] for row in scenarios}):
            rows = sorted(
                [
                    row
                    for row in scenarios
                    if row["model"] == model
                    and row["risk_appetite_expected_br"] == 0.02
                    and row["margin"] == margin
                ],
                key=lambda row: row["lgd"],
            )
            ax.plot(
                [100 * row["lgd"] for row in rows],
                [row["expected_profit"] for row in rows],
                marker="o",
                label=f"margin {margin:.0%}",
            )
        ax.set_title(model)
        ax.set_xlabel("Scenario LGD, %")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("OOT expected profit · unit EAD")
    fig.suptitle("Sensitivity at frozen 2% development-appetite cut-offs")
    _save(fig, path)


def make_figures(data: dict, directory: Path) -> list[str]:
    """Write eleven local aggregate plots; return paths relative to project root."""
    _style()
    directory.mkdir(parents=True, exist_ok=True)
    plots = (
        ("01_temporal_split.png", _temporal),
        ("02_model_comparison.png", _models),
        ("03_feature_diagnostics.png", _features),
        ("04_scorecard.png", _scorecard),
        ("05_ranking.png", _ranking),
        ("06_bootstrap.png", _bootstrap),
        ("07_calibration.png", _calibration),
        ("08_weekly.png", _weekly),
        ("09_monitoring.png", _monitoring),
        ("10_policy.png", _policy),
        ("11_sensitivity.png", _sensitivity),
    )
    for name, function in plots:
        function(data, directory / name)
    return [str((directory / name).relative_to(data["root"])) for name, _ in plots]
