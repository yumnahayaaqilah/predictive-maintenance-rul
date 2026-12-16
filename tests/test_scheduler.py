"""Tests for the maintenance scheduler."""
from itertools import product

import numpy as np
import pytest

from src.scheduler import NOT_SCHEDULED, Costs, expected_costs, schedule_maintenance

COSTS = Costs(maintenance=1.0, failure=10.0, wasted_cycle=0.01)


def test_moves_one_engine_earlier_when_two_are_due_together() -> None:
    # One slot per week. A and B are safe until week 2, C until week 3.
    safe_until = np.array([1.0, 1.0, 2.0])
    schedule = schedule_maintenance(
        safe_until, safe_until, safe_until + 1, capacity=1, horizon=4, period_cycles=1, costs=COSTS
    )
    assert sorted(schedule[:2]) == [0, 1]
    assert schedule[2] == 2


def test_healthy_engine_is_not_scheduled() -> None:
    schedule = schedule_maintenance(
        np.array([120.0]), np.array([103.0]), np.array([125.0]), 2, 16, 5, COSTS
    )
    assert schedule.tolist() == [NOT_SCHEDULED]


def test_expected_cost_matches_hand_calculation() -> None:
    table = expected_costs(
        np.array([10.0]), np.array([5.0]), np.array([15.0]), horizon=2, period_cycles=5, costs=COSTS
    )
    # now: 1 + 10 wasted cycles; in 5 cycles: 1 + 5 wasted; in 10 cycles: 1 + half the extra 9
    assert table[0] == pytest.approx([1.10, 1.05, 5.5])


@pytest.mark.parametrize("seed", range(5))
def test_matches_the_best_of_all_possible_schedules(seed: int) -> None:
    rng = np.random.default_rng(seed)
    lower = rng.uniform(0, 12, size=5)
    pred, upper = lower + 4, lower + 8
    horizon, capacity = 3, 1
    table = expected_costs(pred, lower, upper, horizon, 5, COSTS)

    def total(periods):
        return sum(table[i, t] for i, t in enumerate(periods))

    feasible = [
        periods
        for periods in product(range(horizon + 1), repeat=5)
        if all(periods.count(t) <= capacity for t in range(horizon))
    ]
    schedule = schedule_maintenance(pred, lower, upper, capacity, horizon, 5, COSTS)
    chosen = [horizon if t == NOT_SCHEDULED else t for t in schedule]
    assert total(chosen) == pytest.approx(min(map(total, feasible)), abs=0.005)
    assert all(chosen.count(t) <= capacity for t in range(horizon))
