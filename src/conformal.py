"""Conformal prediction intervals with one half-width per group of predicted RUL."""
import numpy as np


def fit_half_widths(
    label: np.ndarray, pred: np.ndarray, edges: list[float], coverage: float
) -> np.ndarray:
    """Return, for each group, the error size that covers the requested share of rows."""
    errors = np.abs(label - pred)
    groups = np.digitize(pred, edges)
    return np.array(
        [_conformal_quantile(errors[groups == g], coverage) for g in range(len(edges) + 1)]
    )


def predict_interval(
    pred: np.ndarray, edges: list[float], half_widths: np.ndarray, cap: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return lower and upper bounds, kept between 0 and the RUL cap."""
    width = half_widths[np.digitize(pred, edges)]
    return np.clip(pred - width, 0, cap), np.clip(pred + width, 0, cap)


def cross_fit_intervals(
    label: np.ndarray,
    pred: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    edges: list[float],
    coverage: float,
    cap: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Give each fold an interval measured only on the other folds' engines."""
    lower, upper = np.empty(len(pred)), np.empty(len(pred))
    for other_rows, rows in folds:
        half_widths = fit_half_widths(label[other_rows], pred[other_rows], edges, coverage)
        lower[rows], upper[rows] = predict_interval(pred[rows], edges, half_widths, cap)
    return lower, upper


def _conformal_quantile(errors: np.ndarray, coverage: float) -> float:
    """Return the ceil((n + 1) * coverage)-th smallest error."""
    rank = int(np.ceil((len(errors) + 1) * coverage))
    if rank > len(errors):
        raise ValueError(f"{len(errors)} calibration rows are too few for {coverage:.0%} coverage")
    return float(np.sort(errors)[rank - 1])
