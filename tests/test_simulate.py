"""Tests for the maintenance policy simulation."""
import numpy as np
import pytest

from src.scheduler import Costs
from src.simulate import (
    Engine,
    draw_fleets,
    fixed_interval,
    planned,
    rul_threshold,
    simulate_fleet,
)

COSTS = Costs(maintenance=1.0, failure=10.0, wasted_cycle=0.01)


def perfect_engine(life: int) -> Engine:
    """An engine whose predictions are exactly right."""
    rul = np.arange(life - 1, -1, -1, dtype=float)
    return Engine(pred=rul, lower=rul, upper=rul + 1)


def run(engines, policy, capacity=2):
    starts = np.zeros(len(engines), dtype=int)
    return simulate_fleet(engines, starts, policy, capacity, period_cycles=5, costs=COSTS)


def test_fixed_interval_matches_hand_calculation() -> None:
    # Maintained at cycle 20 with 30 cycles left: 1 + 30 * 0.01
    result = run([perfect_engine(50)], fixed_interval(20))
    assert result == pytest.approx({"cost": 1.3, "failures": 0, "wasted_per_engine": 30})


def test_engine_fails_when_interval_is_too_long() -> None:
    result = run([perfect_engine(50)], fixed_interval(60))
    assert result["failures"] == 1
    assert result["cost"] == pytest.approx(10.0)


def test_capacity_makes_the_third_engine_wait() -> None:
    # All three reach the threshold at cycle 45. Two are serviced, the third fails at 50.
    result = run([perfect_engine(50)] * 3, rul_threshold(5), capacity=2)
    assert result["failures"] == 1


def test_planner_avoids_the_conflict_by_starting_earlier() -> None:
    # With RUL 5 the engine is lost once 5 more cycles pass, so plan 1 cycle before that.
    policy = planned(margin=1, capacity=2, horizon=16, period_cycles=5, costs=COSTS)
    result = run([perfect_engine(50)] * 3, policy, capacity=2)
    assert result["failures"] == 0


def test_fleets_are_repeatable() -> None:
    pool = [perfect_engine(life) for life in (30, 40, 50)]
    first, second = (draw_fleets(pool, 10, 2, 20, seed=1) for _ in range(2))
    assert all((a.starts == b.starts).all() for a, b in zip(first, second))
