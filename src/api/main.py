"""HTTP API for RUL prediction and maintenance scheduling."""
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Request

from src.api.predictor import Predictor
from src.api.schemas import (
    HealthResponse,
    PredictRequest,
    PredictResponse,
    ScheduledEngine,
    ScheduleRequest,
    ScheduleResponse,
)
from src.config import HORIZON_PERIODS, MODEL_VERSION, PERIOD_CYCLES
from src.scheduler import (
    NOT_SCHEDULED,
    expected_costs,
    load_costs,
    schedule_maintenance,
)

ROOT = Path(__file__).resolve().parents[2]
COSTS = load_costs(ROOT / "configs/costs.yaml")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model once, before the first request."""
    app.state.predictor = Predictor.load(ROOT / "artifacts")
    yield


app = FastAPI(title="Predictive Maintenance RUL", version=MODEL_VERSION, lifespan=lifespan)


def get_predictor(request: Request) -> Predictor:
    """Return the loaded model. Tests replace this with a small stand-in."""
    return request.app.state.predictor


@app.get("/health")
def health() -> HealthResponse:
    """Report that the service is up."""
    return HealthResponse(status="ok", model_version=MODEL_VERSION)


@app.post("/predict")
def predict(
    request: PredictRequest, predictor: Annotated[Predictor, Depends(get_predictor)]
) -> PredictResponse:
    """Predict the remaining useful life of one engine."""
    history = pd.DataFrame([reading.model_dump() for reading in request.readings])
    rul, lower, upper = predictor.predict(history)
    return PredictResponse(rul=rul, lower=lower, upper=upper, model_version=MODEL_VERSION)


@app.post("/schedule")
def schedule(request: ScheduleRequest) -> ScheduleResponse:
    """Plan maintenance for engines that share one workshop."""
    rul = np.array([engine.rul for engine in request.engines])
    lower = np.array([engine.lower for engine in request.engines])
    upper = np.array([engine.upper for engine in request.engines])
    safe_until = np.maximum(lower - request.safety_margin, 0)
    periods = schedule_maintenance(
        rul, safe_until, upper, request.capacity, HORIZON_PERIODS, PERIOD_CYCLES, COSTS
    )
    # NOT_SCHEDULED is -1, so it picks the last column: the cost of waiting past the horizon.
    cost_table = expected_costs(rul, lower, upper, HORIZON_PERIODS, PERIOD_CYCLES, COSTS)
    estimated_cost = cost_table[np.arange(len(periods)), periods].sum()
    return ScheduleResponse(
        schedule=[
            _describe(engine.engine, int(period))
            for engine, period in zip(request.engines, periods)
        ],
        estimated_cost=round(float(estimated_cost), 3),
        period_cycles=PERIOD_CYCLES,
        horizon_periods=HORIZON_PERIODS,
    )


def _describe(engine: str, period: int) -> ScheduledEngine:
    if period == NOT_SCHEDULED:
        return ScheduledEngine(engine=engine, period=None, cycles_from_now=None)
    return ScheduledEngine(engine=engine, period=period, cycles_from_now=period * PERIOD_CYCLES)
