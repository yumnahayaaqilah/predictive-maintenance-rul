"""Tests for the API. They use a small random model, so no trained files are needed."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from src.api.main import app, get_predictor
from src.api.predictor import INPUT_COLUMNS, Predictor
from src.config import (
    ENSEMBLE_SEEDS,
    FEATURE_SENSORS,
    LSTM_PARAMS,
    MODEL_VERSION,
    SEQUENCE_LENGTH,
)
from src.features import sequence_rows
from src.models.torch_models import LSTMRegressor, TrainedNetwork


class FixedPredictor:
    def predict(self, history: pd.DataFrame) -> tuple[float, float, float]:
        return 30.0, 20.0, 40.0


@pytest.fixture
def client():
    app.dependency_overrides[get_predictor] = FixedPredictor
    yield TestClient(app)
    app.dependency_overrides.clear()


def readings(first: int, last: int) -> list[dict]:
    sensors = dict.fromkeys(FEATURE_SENSORS, 1.0)
    return [{"cycle": cycle, **sensors} for cycle in range(first, last + 1)]


def estimate(name: str, rul: float) -> dict:
    return {"engine": name, "rul": rul, "lower": max(rul - 5, 0), "upper": rul + 5}


def test_health_reports_model_version(client) -> None:
    assert client.get("/health").json() == {"status": "ok", "model_version": MODEL_VERSION}


def test_predict_returns_rul_and_interval(client) -> None:
    response = client.post("/predict", json={"readings": readings(51, 100)})
    assert response.status_code == 200
    assert response.json() == {
        "rul": 30.0, "lower": 20.0, "upper": 40.0, "model_version": MODEL_VERSION,
    }


def test_young_engine_may_send_a_short_history(client) -> None:
    assert client.post("/predict", json={"readings": readings(1, 20)}).status_code == 200


@pytest.mark.parametrize(
    "history",
    [
        [],
        readings(91, 100),  # cycle 100 needs its last 50 cycles
        readings(1, 10) + readings(12, 20),  # cycle 11 is missing
        [{"cycle": 1}],  # no sensors
        [{**readings(1, 1)[0], "s2": "hot"}],  # not a number
    ],
)
def test_bad_history_is_rejected(client, history) -> None:
    assert client.post("/predict", json={"readings": history}).status_code == 422


def test_schedule_moves_one_engine_earlier_when_the_workshop_is_full(client) -> None:
    engines = [estimate(name, 40) for name in "ABC"]
    response = client.post("/schedule", json={"engines": engines, "capacity": 2})
    periods = sorted(engine["period"] for engine in response.json()["schedule"])
    assert periods[0] < periods[1] == periods[2]


def test_healthy_engine_is_not_scheduled(client) -> None:
    body = {"engines": [{"engine": "A", "rul": 125, "lower": 108, "upper": 125}]}
    plan = client.post("/schedule", json=body).json()["schedule"]
    assert plan == [{"engine": "A", "period": None, "cycles_from_now": None}]


@pytest.mark.parametrize(
    "body",
    [
        {"engines": []},
        {"engines": [estimate("A", 40), estimate("A", 50)]},  # same name twice
        {"engines": [{"engine": "A", "rul": 40, "lower": 50, "upper": 60}]},
        {"engines": [estimate("A", 40)], "capacity": 0},
    ],
)
def test_bad_schedule_request_is_rejected(client, body) -> None:
    assert client.post("/schedule", json=body).status_code == 422


def test_loaded_predictor_averages_the_saved_models(tmp_path) -> None:
    n_columns = len(INPUT_COLUMNS)
    models = []
    for seed in ENSEMBLE_SEEDS:
        torch.manual_seed(seed)
        network = LSTMRegressor(n_columns, LSTM_PARAMS["hidden_size"], LSTM_PARAMS["dropout"])
        models.append(TrainedNetwork(network, np.zeros(n_columns), np.ones(n_columns), 125.0))
        models[-1].save(tmp_path / f"lstm_seed{seed}.pt")
    (tmp_path / "half_widths.json").write_text(json.dumps([5.0] * 5))
    history = pd.DataFrame(readings(1, 60))

    rul, lower, upper = Predictor.load(tmp_path).predict(history)

    values = history[INPUT_COLUMNS].to_numpy(dtype=float)
    window = sequence_rows(history.assign(unit=0), SEQUENCE_LENGTH)[-1:]
    mean = np.mean([model.predict(values, window)[0] for model in models])
    assert rul == pytest.approx(np.clip(mean, 0, 125))
    assert 0 <= lower <= rul <= upper <= 125
