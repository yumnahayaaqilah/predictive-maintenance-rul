"""Evaluation metrics for RUL predictions."""
import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import root_mean_squared_error


def rmse_report(rul: ArrayLike, pred: ArrayLike, cap: int) -> dict[str, float]:
    """Return RMSE against the capped label (primary) and the raw label."""
    return {
        "rmse_capped": root_mean_squared_error(np.minimum(rul, cap), pred),
        "rmse_raw": root_mean_squared_error(rul, pred),
    }