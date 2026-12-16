"""1D-CNN and LSTM for RUL regression, trained with early stopping."""
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn


class CNNRegressor(nn.Module):
    """Two convolution layers that look for short patterns along the cycles."""

    def __init__(self, n_features: int, length: int, channels: tuple[int, int], dropout: float):
        super().__init__()
        first, second = channels
        self.layers = nn.Sequential(
            nn.Conv1d(n_features, first, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(first, second, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(second * length, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        return self.layers(sequences.transpose(1, 2)).squeeze(1)


class LSTMRegressor(nn.Module):
    """One LSTM layer that reads the cycles in order and predicts from its last state."""

    def __init__(self, n_features: int, hidden_size: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        states, _ = self.lstm(sequences)
        return self.head(states[:, -1]).squeeze(1)


def split_stop_units(
    rows: np.ndarray, units: np.ndarray, n_units: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out whole units from the training rows to decide when to stop."""
    rng = np.random.default_rng(seed)
    held_out = rng.choice(np.unique(units[rows]), n_units, replace=False)
    is_held_out = np.isin(units[rows], held_out)
    return rows[~is_held_out], rows[is_held_out]


@dataclass
class TrainedNetwork:
    """A fitted network with the scaling it was trained on."""

    network: nn.Module
    mean: np.ndarray
    std: np.ndarray
    label_scale: float

    def predict(self, values: np.ndarray, windows: np.ndarray) -> np.ndarray:
        """Predict RUL for each window of row positions in `values`."""
        inputs = torch.tensor((values - self.mean) / self.std, dtype=torch.float32)
        return _predict(self.network, inputs, torch.tensor(windows)) * self.label_scale

    def save(self, path: Path) -> None:
        """Save weights and scaling to one file."""
        torch.save(
            {
                "weights": self.network.state_dict(),
                "mean": torch.tensor(self.mean),
                "std": torch.tensor(self.std),
                "label_scale": self.label_scale,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path, network: nn.Module) -> "TrainedNetwork":
        """Rebuild a saved model into an untrained network of the same shape."""
        saved = torch.load(path, weights_only=True)
        network.load_state_dict(saved["weights"])
        return cls(network, saved["mean"].numpy(), saved["std"].numpy(), saved["label_scale"])


def train_network(
    make_network: Callable[[], nn.Module],
    values: np.ndarray,
    target: np.ndarray,
    units: np.ndarray,
    windows: np.ndarray,
    rows: np.ndarray,
    learning_rate: float,
    training: dict[str, int],
    seed: int,
) -> TrainedNetwork:
    """Train one network on the given rows, holding out some units for early stopping."""
    fit_rows, stop_rows = split_stop_units(rows, units, training["stop_units"], seed)
    scaler = StandardScaler().fit(values[fit_rows])
    inputs = torch.tensor(scaler.transform(values), dtype=torch.float32)
    label_scale = float(target.max())
    labels = torch.tensor(target / label_scale, dtype=torch.float32)
    torch.manual_seed(seed)
    network = make_network()
    _fit(
        network, inputs, labels, torch.tensor(windows), fit_rows, stop_rows, learning_rate, training
    )
    return TrainedNetwork(network, scaler.mean_, scaler.scale_, label_scale)


def predict_out_of_fold(
    make_network: Callable[[], nn.Module],
    values: np.ndarray,
    target: np.ndarray,
    units: np.ndarray,
    windows: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    learning_rate: float,
    training: dict[str, int],
    seed: int,
) -> np.ndarray:
    """Train one network per fold and predict the units that fold never saw."""
    predictions = np.empty(len(target))
    for train_rows, valid_rows in folds:
        trained = train_network(
            make_network, values, target, units, windows, train_rows, learning_rate, training, seed
        )
        predictions[valid_rows] = trained.predict(values, windows[valid_rows])
    return predictions


def _fit(network, inputs, labels, window_rows, fit_rows, stop_rows, learning_rate, training) -> None:
    """Train until the held-out units stop improving, then restore the best weights."""
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    loss_function = nn.MSELoss()
    fit_rows = torch.tensor(fit_rows)
    stop_labels = labels[stop_rows].numpy()
    best_loss, best_weights, best_epoch = np.inf, None, 0
    for epoch in range(training["max_epochs"]):
        network.train()
        shuffled = fit_rows[torch.randperm(len(fit_rows))]
        for batch in shuffled.split(training["batch_size"]):
            optimizer.zero_grad()
            loss = loss_function(network(inputs[window_rows[batch]]), labels[batch])
            loss.backward()
            optimizer.step()
        stop_predictions = _predict(network, inputs, window_rows[stop_rows])
        stop_loss = np.mean((stop_predictions - stop_labels) ** 2)
        if stop_loss < best_loss:
            best_loss, best_epoch = stop_loss, epoch
            best_weights = {name: weight.clone() for name, weight in network.state_dict().items()}
        elif epoch - best_epoch >= training["patience"]:
            break
    network.load_state_dict(best_weights)


def _predict(network: nn.Module, inputs: torch.Tensor, window_rows: torch.Tensor) -> np.ndarray:
    """Predict in chunks with dropout turned off."""
    network.eval()
    with torch.no_grad():
        return torch.cat([network(inputs[chunk]) for chunk in window_rows.split(4096)]).numpy()
