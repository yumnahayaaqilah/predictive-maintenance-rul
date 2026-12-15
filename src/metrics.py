"""Evaluation metrics for RUL predictions."""
import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def rmse_report(rul: ArrayLike, pred: ArrayLike, cap: int) -> dict[str, float]:
    """Return RMSE against the capped label (primary) and the raw label."""
    return {
        "rmse_capped": root_mean_squared_error(np.minimum(rul, cap), pred),
        "rmse_raw": root_mean_squared_error(rul, pred),
    }

def nasa_penalty(label: ArrayLike, pred: ArrayLike) -> np.ndarray:
    """Return the NASA score of each prediction. Late predictions cost more than early ones."""
    error = np.asarray(pred, dtype=float) - np.asarray(label, dtype=float)
    return np.where(error < 0, np.exp(-error / 13), np.exp(error / 10)) - 1


def score_report(rul: ArrayLike, pred: ArrayLike, cap: int) -> dict[str, float]:
    """Return every validation metric. MAE and NASA score use the capped label."""
    label = np.minimum(rul, cap)
    return {
        **rmse_report(rul, pred, cap),
        "mae_capped": mean_absolute_error(label, pred),
        "nasa_mean": float(nasa_penalty(label, pred).mean()),
    }