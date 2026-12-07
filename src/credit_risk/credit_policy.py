"""Scenario-only credit policy on frozen development probabilities."""

from __future__ import annotations

import numpy as np


def policy_frontier(y, pd_bad) -> dict[str, np.ndarray]:
    """All attainable APPROVE counts; equal PD values stay together."""
    labels = np.asarray(y, dtype=int)
    probability = np.asarray(pd_bad, dtype=float)
    if (
        len(labels) != len(probability)
        or not len(labels)
        or not np.isin(labels, [0, 1]).all()
        or not np.isfinite(probability).all()
        or ((probability < 0) | (probability > 1)).any()
    ):
        raise ValueError("Policy requires aligned binary labels and finite PD")
    order = np.argsort(probability, kind="stable")
    p = probability[order]
    yy = labels[order]
    unique, first, counts = np.unique(p, return_index=True, return_counts=True)
    bad = np.add.reduceat(yy, first)
    p_sum = np.add.reduceat(p, first)
    return {
        "cutoff": unique,
        "approved": np.cumsum(counts),
        "observed_bad": np.cumsum(bad),
        "expected_bad": np.cumsum(p_sum),
    }


def evaluate_policy(
    frontier: dict,
    approved: int,
    *,
    lgd: float,
    margin: float,
    costs: float,
    total: int,
) -> dict:
    """Expected and conditional observed unit-EAD outcomes at an attainable count."""
    counts = frontier["approved"]
    if approved == 0:
        return {
            "cutoff": None,
            "approved": 0,
            "approval_rate": 0.0,
            "observed_approved_br": None,
            "expected_approved_br": None,
            "expected_loss": 0.0,
            "expected_profit": 0.0,
            "conditional_realized_outcome": 0.0,
        }
    locations = np.flatnonzero(counts == approved)
    if len(locations) != 1:
        raise ValueError("Requested approval count would split a PD tie")
    index = int(locations[0])
    observed_bad = int(frontier["observed_bad"][index])
    expected_bad = float(frontier["expected_bad"][index])
    return {
        "cutoff": float(frontier["cutoff"][index]),
        "approved": approved,
        "approval_rate": approved / total,
        "observed_approved_br": observed_bad / approved,
        "expected_approved_br": expected_bad / approved,
        "expected_loss": lgd * expected_bad,
        "expected_profit": (approved - expected_bad) * margin
        - expected_bad * lgd
        - approved * costs,
        "conditional_realized_outcome": (approved - observed_bad) * margin
        - observed_bad * lgd
        - approved * costs,
    }


def choose_policy(
    y, pd_bad, *, lgd: float, margin: float, costs: float, appetite: float
) -> dict:
    """Maximize total expected unit profit under expected approved bad rate."""
    if min(lgd, margin, costs, appetite) < 0 or max(lgd, margin, costs, appetite) > 1:
        raise ValueError("Scenario rates must be in [0, 1]")
    frontier = policy_frontier(y, pd_bad)
    n = len(y)
    counts = frontier["approved"]
    expected_bad = frontier["expected_bad"]
    profit = (counts - expected_bad) * margin - expected_bad * lgd - counts * costs
    feasible = expected_bad / counts <= appetite + 1e-15
    feasible &= profit > 0
    if not feasible.any():
        chosen = 0
    else:
        candidates = np.flatnonzero(feasible)
        best_profit = np.max(profit[candidates])
        # Stable tie rule: the smallest approval count among equal maxima.
        chosen = int(
            counts[
                candidates[
                    np.flatnonzero(
                        np.isclose(profit[candidates], best_profit, atol=1e-12, rtol=0)
                    )[0]
                ]
            ]
        )
    return {
        **evaluate_policy(
            frontier, chosen, lgd=lgd, margin=margin, costs=costs, total=n
        ),
        "risk_appetite_expected_br": appetite,
        "lgd": lgd,
        "margin": margin,
        "costs": costs,
        "ead": 1.0,
    }


def common_attainable_counts(
    frontiers: dict[str, dict], total: int, targets: list[float]
) -> list[dict]:
    """Find shared whole-tie approval counts; never divide a tie for parity."""
    common: set[int] | None = None
    for frontier in frontiers.values():
        reachable = set(frontier["approved"].tolist()) | {0}
        common = reachable if common is None else common & reachable
    if common is None:
        return []
    common.discard(0)
    common.discard(total)
    if not common:
        return []
    available = np.array(sorted(common), dtype=int)
    selected = []
    for target in targets:
        nearest = int(available[np.argmin(np.abs(available - target * total))])
        if nearest not in [row["approved"] for row in selected]:
            selected.append(
                {
                    "target_rate": target,
                    "approved": nearest,
                    "actual_rate": nearest / total,
                }
            )
    return selected


def fractional_volume_diagnostic(
    y, pd_bad, approved: int, *, lgd: float, margin: float, costs: float
) -> dict:
    """Equal-volume expectation with a uniform fraction of one boundary tie.

    This is an analytical comparison, not an executable PD cut-off policy.
    """
    frontier = policy_frontier(y, pd_bad)
    total = len(y)
    if approved < 0 or approved > total:
        raise ValueError("Requested volume outside the sample")
    if approved == 0:
        return {
            **evaluate_policy(
                frontier, 0, lgd=lgd, margin=margin, costs=costs, total=total
            ),
            "boundary_tie_fraction": None,
            "executable_cutoff": False,
        }
    counts = frontier["approved"]
    index = int(np.searchsorted(counts, approved, side="left"))
    previous_count = int(counts[index - 1]) if index else 0
    previous_expected = float(frontier["expected_bad"][index - 1]) if index else 0.0
    previous_observed = float(frontier["observed_bad"][index - 1]) if index else 0.0
    fraction = (approved - previous_count) / (int(counts[index]) - previous_count)
    expected_bad = previous_expected + fraction * (
        float(frontier["expected_bad"][index]) - previous_expected
    )
    observed_bad = previous_observed + fraction * (
        float(frontier["observed_bad"][index]) - previous_observed
    )
    return {
        "approved": approved,
        "approval_rate": approved / total,
        "boundary_pd": float(frontier["cutoff"][index]),
        "boundary_tie_fraction": fraction,
        "executable_cutoff": fraction == 1,
        "expected_approved_br": expected_bad / approved,
        "observed_approved_br": observed_bad / approved,
        "expected_loss": lgd * expected_bad,
        "expected_profit": (approved - expected_bad) * margin
        - expected_bad * lgd
        - approved * costs,
        "conditional_realized_outcome": (approved - observed_bad) * margin
        - observed_bad * lgd
        - approved * costs,
    }
