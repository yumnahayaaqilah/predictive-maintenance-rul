"""Loads the saved LSTM ensemble and predicts the RUL of one engine."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ENSEMBLE_SEEDS,
    FEATURE_SENSORS,
    INTERVAL_EDGES,
    LSTM_PARAMS,
    RUL_CAP,
    SEQUENCE_LENGTH,
)
from src.conformal import predict_interval
from src.features import sequence_rows
from src.models.torch_models import LSTMRegressor, TrainedNetwork

INPUT_COLUMNS = FEATURE_SENSORS + ["cycle"]


@dataclass(frozen=True)
class Predictor:
    """Average of the trained LSTMs with its interval widths."""

    models: list[TrainedNetwork]
    half_widths: np.ndarray

    @classmethod
    def load(cls, folder: Path) -> "Predictor":
        """Read the files written by notebooks/04_uncertainty.ipynb."""
        models = [
            TrainedNetwork.load(
                folder / f"lstm_seed{seed}.pt",
                LSTMRegressor(
                    len(INPUT_COLUMNS), LSTM_PARAMS["hidden_size"], LSTM_PARAMS["dropout"]
                ),
            )
            for seed in ENSEMBLE_SEEDS
        ]
        half_widths = json.loads((folder / "half_widths.json").read_text(encoding="utf-8"))
        return cls(models, np.array(half_widths))

    def predict(self, history: pd.DataFrame) -> tuple[float, float, float]:
        """Return RUL, lower, and upper bound after the last cycle in `history`."""
        values = history[INPUT_COLUMNS].to_numpy(dtype=float)
        last_window = sequence_rows(history.assign(unit=0), SEQUENCE_LENGTH)[-1:]
        pred = np.mean([model.predict(values, last_window) for model in self.models], axis=0)
        lower, upper = predict_interval(pred, INTERVAL_EDGES, self.half_widths, RUL_CAP)
        return float(np.clip(pred, 0, RUL_CAP)[0]), float(lower[0]), float(upper[0])
