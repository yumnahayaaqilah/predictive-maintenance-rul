"""Maintenance schedule under a workshop capacity limit, solved with OR-Tools CP-SAT."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from ortools.sat.python import cp_model

NOT_SCHEDULED = -1
COST_SCALE = 1000  # CP-SAT only works with integers


@dataclass(frozen=True)
class Costs:
    """Relative cost assumptions."""

    maintenance: float
    failure: float
    wasted_cycle: float


def load_costs(path: Path) -> Costs:
    """Read the cost assumptions from YAML."""
    return Costs(**yaml.safe_load(path.read_text(encoding="utf-8")))


def expected_costs(
    pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    horizon: int,
    period_cycles: int,
    costs: Costs,
) -> np.ndarray:
    """Return the cost of maintaining each engine (row) in each period (column).

    The last column is the cost of waiting until after the horizon. Failure risk is 0 up to
    the lower bound, 1 from the upper bound, and rises in a straight line between them.
    """
    cycles_ahead = np.arange(horizon + 1) * period_cycles
    interval = np.maximum(upper - lower, 1e-9)
    risk = np.clip((cycles_ahead - lower[:, None]) / interval[:, None], 0, 1)
    wasted = np.maximum(pred[:, None] - cycles_ahead, 0)
    return (
        costs.maintenance
        + costs.wasted_cycle * wasted
        + (costs.failure - costs.maintenance) * risk
    )


def schedule_maintenance(
    pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    capacity: int,
    horizon: int,
    period_cycles: int,
    costs: Costs,
) -> np.ndarray:
    """Return the period for each engine: 0 is now, NOT_SCHEDULED is beyond the horizon."""
    schedule = np.full(len(pred), NOT_SCHEDULED)
    due = np.flatnonzero(lower <= horizon * period_cycles)
    if len(due) == 0:
        return schedule
    table = expected_costs(pred[due], lower[due], upper[due], horizon, period_cycles, costs)
    table = np.rint(table * COST_SCALE).astype(int)

    model = cp_model.CpModel()
    chosen = [
        [model.new_bool_var(f"engine{i}_period{t}") for t in range(horizon + 1)]
        for i in range(len(due))
    ]
    for engine in chosen:
        model.add_exactly_one(engine)
    for t in range(horizon):
        model.add(sum(engine[t] for engine in chosen) <= capacity)
    model.minimize(
        sum(
            int(table[i, t]) * chosen[i][t] for i in range(len(due)) for t in range(horizon + 1)
        )
    )

    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1  # one worker keeps the result repeatable
    if solver.solve(model) != cp_model.OPTIMAL:
        raise RuntimeError("CP-SAT did not find an optimal schedule")
    for i, engine in enumerate(chosen):
        period = next(t for t in range(horizon + 1) if solver.value(engine[t]))
        if period < horizon:
            schedule[due[i]] = period
    return schedule
