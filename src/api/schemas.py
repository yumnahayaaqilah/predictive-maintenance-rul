"""Request and response formats for the API. Invalid requests get a 422 error."""
from typing import Self

from pydantic import BaseModel, Field, FiniteFloat, create_model, model_validator

from src.config import CAPACITY, FEATURE_SENSORS, SAFETY_MARGIN, SEQUENCE_LENGTH

# One flight: its cycle number and the sensors the model was trained on.
Reading = create_model(
    "Reading",
    cycle=(int, Field(ge=1)),
    **{sensor: (FiniteFloat, ...) for sensor in FEATURE_SENSORS},
)


class PredictRequest(BaseModel):
    """Recent flights of one engine, oldest first."""

    readings: list[Reading] = Field(min_length=1)

    @model_validator(mode="after")
    def check_history(self) -> Self:
        cycles = [reading.cycle for reading in self.readings]
        if cycles != list(range(cycles[0], cycles[0] + len(cycles))):
            raise ValueError("cycles must be consecutive, oldest first")
        needed = min(cycles[-1], SEQUENCE_LENGTH)
        if len(cycles) < needed:
            raise ValueError(
                f"an engine at cycle {cycles[-1]} needs its last {needed} cycles, got {len(cycles)}"
            )
        return self


class PredictResponse(BaseModel):
    """Predicted remaining useful life with its 90% interval, in cycles."""

    rul: float
    lower: float
    upper: float
    model_version: str


class EngineEstimate(BaseModel):
    """One engine as returned by /predict, with a name to recognize it."""

    engine: str = Field(min_length=1)
    rul: FiniteFloat = Field(ge=0)
    lower: FiniteFloat = Field(ge=0)
    upper: FiniteFloat = Field(ge=0)

    @model_validator(mode="after")
    def check_order(self) -> Self:
        if not self.lower <= self.rul <= self.upper:
            raise ValueError("expected lower <= rul <= upper")
        return self


class ScheduleRequest(BaseModel):
    """Engines that share one workshop."""

    engines: list[EngineEstimate] = Field(min_length=1)
    capacity: int = Field(default=CAPACITY, ge=1)
    safety_margin: FiniteFloat = Field(default=SAFETY_MARGIN, ge=0)

    @model_validator(mode="after")
    def check_names(self) -> Self:
        names = [engine.engine for engine in self.engines]
        if len(set(names)) != len(names):
            raise ValueError("engine names must be unique")
        return self


class ScheduledEngine(BaseModel):
    """Period 0 is now. Both fields are null when maintenance can wait past the horizon."""

    engine: str
    period: int | None
    cycles_from_now: int | None


class ScheduleResponse(BaseModel):
    """Maintenance plan and its estimated cost, where one planned maintenance costs 1."""

    schedule: list[ScheduledEngine]
    estimated_cost: float
    period_cycles: int
    horizon_periods: int


class HealthResponse(BaseModel):
    """Service status."""

    status: str
    model_version: str
