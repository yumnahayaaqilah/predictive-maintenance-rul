"""Replay engine lives to compare maintenance policies by cost."""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.scheduler import Costs, schedule_maintenance


@dataclass(frozen=True)
class Engine:
    """One recorded life. Position 0 holds the values known after cycle 1."""

    pred: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    @property
    def life(self) -> int:
        return len(self.pred)


@dataclass(frozen=True)
class FleetView:
    """What the workshop can see about the engines still flying."""

    age: np.ndarray
    pred: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


# A policy returns positions in the view, most urgent first.
Policy = Callable[[FleetView], np.ndarray]


def fixed_interval(interval: int) -> Policy:
    """Maintain every engine at a set age, oldest first. Uses no predictions."""

    def choose(view: FleetView) -> np.ndarray:
        due = np.flatnonzero(view.age >= interval)
        return due[np.argsort(-view.age[due], kind="stable")]

    return choose


def rul_threshold(threshold: float) -> Policy:
    """Maintain engines whose predicted RUL is at or below a threshold, lowest first."""

    def choose(view: FleetView) -> np.ndarray:
        due = np.flatnonzero(view.pred <= threshold)
        return due[np.argsort(view.pred[due], kind="stable")]

    return choose


def planned(
    margin: float, capacity: int, horizon: int, period_cycles: int, costs: Costs
) -> Policy:
    """Plan ahead with OR-Tools and act on the first period of the plan."""

    def choose(view: FleetView) -> np.ndarray:
        safe_until = np.maximum(view.lower - margin, 0)
        schedule = schedule_maintenance(
            view.pred, safe_until, view.upper, capacity, horizon, period_cycles, costs
        )
        return np.flatnonzero(schedule == 0)

    return choose


def simulate_fleet(
    engines: list[Engine],
    starts: np.ndarray,
    policy: Policy,
    capacity: int,
    period_cycles: int,
    costs: Costs,
) -> dict[str, float]:
    """Replay one fleet until every engine is maintained or has failed."""
    lives = np.array([engine.life for engine in engines])
    flying = np.ones(len(engines), dtype=bool)
    failures, maintained, wasted_cycles, now = 0, 0, 0, 0
    while flying.any():
        now += period_cycles
        age = now - starts
        failed = flying & (age >= lives)
        failures += int(failed.sum())
        flying &= ~failed

        ids = np.flatnonzero(flying & (age >= 1))
        if len(ids) == 0:
            continue
        view = FleetView(
            age=age[ids],
            pred=np.array([engines[i].pred[age[i] - 1] for i in ids]),
            lower=np.array([engines[i].lower[age[i] - 1] for i in ids]),
            upper=np.array([engines[i].upper[age[i] - 1] for i in ids]),
        )
        serviced = ids[policy(view)[:capacity]]
        maintained += len(serviced)
        wasted_cycles += int((lives[serviced] - age[serviced]).sum())
        flying[serviced] = False
    return {
        "cost": costs.failure * failures
        + costs.maintenance * maintained
        + costs.wasted_cycle * wasted_cycles,
        "failures": failures,
        "wasted_per_engine": wasted_cycles / max(maintained, 1),
    }


@dataclass(frozen=True)
class Fleet:
    """Engines drawn from a pool, each with its own first flight."""

    engines: list[Engine]
    starts: np.ndarray


def draw_fleets(
    pool: list[Engine], size: int, n_fleets: int, start_spread: int, seed: int
) -> list[Fleet]:
    """Draw fleets with replacement, with start times spread at random."""
    rng = np.random.default_rng(seed)
    return [
        Fleet(
            engines=[pool[i] for i in rng.integers(0, len(pool), size)],
            starts=rng.integers(0, start_spread + 1, size),
        )
        for _ in range(n_fleets)
    ]


def average_result(
    fleets: list[Fleet], policy: Policy, capacity: int, period_cycles: int, costs: Costs
) -> dict[str, float]:
    """Return the mean outcome of one policy over several fleets."""
    results = [
        simulate_fleet(fleet.engines, fleet.starts, policy, capacity, period_cycles, costs)
        for fleet in fleets
    ]
    return pd.DataFrame(results).mean().to_dict()


def tune_then_score(
    make_policy: Callable[[float], Policy],
    settings: list[float],
    tuning_fleets: list[Fleet],
    scoring_fleets: list[Fleet],
    capacity: int,
    period_cycles: int,
    costs: Costs,
) -> dict[str, float]:
    """Pick the cheapest setting on one set of fleets, then score it on the other."""
    best = min(
        settings,
        key=lambda setting: average_result(
            tuning_fleets, make_policy(setting), capacity, period_cycles, costs
        )["cost"],
    )
    scored = average_result(scoring_fleets, make_policy(best), capacity, period_cycles, costs)
    return {"setting": best, **scored}
