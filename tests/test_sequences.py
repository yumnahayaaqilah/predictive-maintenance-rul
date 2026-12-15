"""Tests for sequence windows and sequence models."""
import numpy as np
import pandas as pd
import torch

from src.features import sequence_rows
from src.models.torch_models import CNNRegressor, LSTMRegressor, split_stop_units

DF = pd.DataFrame({"unit": [1, 1, 1, 1, 2, 2], "cycle": [1, 2, 3, 4, 1, 2]})


def test_window_holds_last_cycles_oldest_first() -> None:
    assert sequence_rows(DF, 3)[3].tolist() == [1, 2, 3]


def test_short_history_repeats_first_cycle_of_same_unit() -> None:
    windows = sequence_rows(DF, 3)
    assert windows[0].tolist() == [0, 0, 0]
    assert windows[5].tolist() == [4, 4, 5]


def test_stop_units_are_not_used_for_fitting() -> None:
    units = np.repeat(np.arange(10), 5)
    fit_rows, stop_rows = split_stop_units(np.arange(50), units, n_units=2, seed=42)
    assert set(units[fit_rows]).isdisjoint(units[stop_rows])
    assert len(set(units[stop_rows])) == 2
    assert len(fit_rows) + len(stop_rows) == 50


def test_networks_return_one_prediction_per_sequence() -> None:
    sequences = torch.zeros(4, 50, 15)
    assert CNNRegressor(15, 50, (16, 32), 0.2)(sequences).shape == (4,)
    assert LSTMRegressor(15, 32, 0.2)(sequences).shape == (4,)
