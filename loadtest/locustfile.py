"""Load test: each simulated user sends requests without pausing.

Needs the NASA test file and the predictions saved by notebooks/04_uncertainty.ipynb.
"""
import random
from pathlib import Path

import pandas as pd
from locust import FastHttpUser, task

from src.config import FEATURE_SENSORS, RUL_CAP, SEQUENCE_LENGTH
from src.data import load_cmapss

DATA = Path(__file__).resolve().parents[1] / "data"


def load_histories() -> list[dict]:
    """Return one /predict request for each test engine."""
    flights = load_cmapss(DATA / "raw/test_FD001.txt")[["unit", "cycle", *FEATURE_SENSORS]]
    return [
        {"readings": engine.drop(columns="unit").tail(SEQUENCE_LENGTH).to_dict("records")}
        for _, engine in flights.groupby("unit")
    ]


def load_fleet() -> dict:
    """Return one /schedule request that holds all test engines."""
    fleet = pd.read_csv(DATA / "processed/test_lstm_ensemble.csv")
    fleet["rul"] = fleet["prediction"].clip(0, RUL_CAP)
    fleet["engine"] = "engine " + fleet["unit"].astype(str)
    return {"engines": fleet[["engine", "rul", "lower", "upper"]].to_dict("records")}


HISTORIES = load_histories()
FLEET = load_fleet()


class ApiUser(FastHttpUser):
    """Sends about ten predictions for every schedule."""

    @task(10)
    def predict(self) -> None:
        self.client.post("/predict", json=random.choice(HISTORIES))

    @task(1)
    def schedule(self) -> None:
        self.client.post("/schedule", json=FLEET)
