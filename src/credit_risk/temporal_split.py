"""Small, target-free helper for chronological whole-week boundaries."""

import json
from collections.abc import Sequence
from itertools import accumulate
from math import isclose
from pathlib import Path


def select_week_cuts(
    weekly_counts: Sequence[int],
    shares: tuple[float, float, float, float] = (0.60, 0.15, 0.10, 0.15),
) -> tuple[int, int, int]:
    """Return end-exclusive week indices, minimizing cumulative count error.

    Each split receives at least one full week. Ties go to the earlier cut.
    """
    if len(weekly_counts) < 4 or any(n <= 0 for n in weekly_counts):
        raise ValueError("At least four nonempty weekly cohorts are required")
    if (
        len(shares) != 4
        or any(share <= 0 for share in shares)
        or not isclose(sum(shares), 1.0)
    ):
        raise ValueError("Four positive shares must sum to one")

    cumulative = list(accumulate(weekly_counts))
    total = cumulative[-1]
    cuts: list[int] = []
    previous = 0
    for boundary_number in range(1, 4):
        target_count = total * sum(shares[:boundary_number])
        latest = len(weekly_counts) - (4 - boundary_number)
        cut = min(
            range(previous + 1, latest + 1),
            key=lambda index: (abs(cumulative[index - 1] - target_count), index),
        )
        cuts.append(cut)
        previous = cut
    return cuts[0], cuts[1], cuts[2]


def save_split_metadata(metadata: dict, directory: Path) -> Path:
    """Save candidate metadata once; synthetic and real paths are distinct."""
    source = metadata.get("source")
    if source not in {"synthetic", "real"}:
        raise ValueError("Metadata source must be synthetic or real")
    filename = (
        "temporal_split_real.json"
        if source == "real"
        else "temporal_split_synthetic.json"
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    with path.open("x", encoding="utf-8") as target:
        json.dump(metadata, target, indent=2, ensure_ascii=False)
        target.write("\n")
    return path
