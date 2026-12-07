"""Small presentation helpers for the read-only Russian research notebooks."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Markdown, display

from credit_risk.report import load_report_data

COLORS = {
    "M00": "#7f8c8d",
    "M01": "#2980b9",
    "M02": "#16a085",
    "M03": "#8e44ad",
    "M04": "#6c3483",
    "M05": "#d35400",
    "M07": "#c0392b",
}


def project_root() -> Path:
    current = Path.cwd().resolve()
    for path in (current, *current.parents):
        if (path / "pyproject.toml").is_file() and (path / "src/credit_risk").is_dir():
            return path
    raise FileNotFoundError(
        "Корень проекта не найден; откройте notebook из каталога проекта."
    )


def verified_data() -> dict:
    root = project_root()
    try:
        return load_report_data(root)
    except (FileNotFoundError, ValueError) as error:
        raise RuntimeError(
            "Не найдены или не прошли проверку локальные исследовательские артефакты. "
            "Синтетические примеры можно изучать отдельно; "
            "фактические метрики не подменяются."
        ) from error


def table(
    frame: pd.DataFrame, names: dict[str, str] | None = None, limit: int = 15
) -> None:
    shown = frame.rename(columns=names or {}).head(limit)
    display(shown.style.format(precision=4, na_rep="—"))


def conclusion(text: str) -> None:
    display(Markdown("**Вывод по проверенным данным.** " + text))


def chart(title: str, x_label: str, y_label: str, *, size=(9, 4)):
    fig, ax = plt.subplots(figsize=size)
    ax.set(title=title, xlabel=x_label, ylabel=y_label)
    ax.grid(alpha=0.2)
    return fig, ax
