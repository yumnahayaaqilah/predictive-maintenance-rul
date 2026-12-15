"""Rolling features and sequence windows built from each unit's current and past cycles."""
import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame, sensors: list[str], windows: list[int]) -> pd.DataFrame:
    """Return raw sensors plus rolling mean, std, and slope for each window.

    Early cycles use however many past cycles exist.
    """
    parts = [df[sensors]]
    for window in windows:
        mean = _rolling(df[sensors], df["unit"], window).mean().droplevel("unit")
        std = _rolling(df[sensors], df["unit"], window).std().droplevel("unit").fillna(0)
        slope = _rolling_slope(df, sensors, window, mean)
        parts += [
            mean.add_suffix(f"_mean{window}"),
            std.add_suffix(f"_std{window}"),
            slope.add_suffix(f"_slope{window}"),
        ]
    return pd.concat(parts, axis=1)


def _rolling(values: pd.DataFrame, unit: pd.Series, window: int):
    """Group by unit so a window never crosses into another engine."""
    return values.groupby(unit).rolling(window, min_periods=1)


def _rolling_slope(
    df: pd.DataFrame, sensors: list[str], window: int, sensor_mean: pd.DataFrame
) -> pd.DataFrame:
    """Return the least-squares slope of each sensor per cycle: cov(sensor, cycle) / var(cycle)."""
    cycle = df["cycle"].astype(float)
    products = df[sensors].mul(cycle, axis=0).assign(cycle=cycle, cycle_sq=cycle**2)
    means = _rolling(products, df["unit"], window).mean().droplevel("unit")
    covariance = means[sensors] - sensor_mean.mul(means["cycle"], axis=0)
    variance = means["cycle_sq"] - means["cycle"] ** 2
    return covariance.div(variance.where(df["cycle"] > 1), axis=0).fillna(0)


def sequence_rows(df: pd.DataFrame, length: int) -> np.ndarray:
    """Return, for each row, the positions of its last `length` cycles, oldest first.

    When a unit has fewer past cycles, its first cycle is repeated.
    Rows must be ordered by unit, then cycle.
    """
    position = np.arange(len(df))
    unit_start = position - df.groupby("unit").cumcount().to_numpy()
    offsets = np.arange(length - 1, -1, -1)
    return np.maximum(position[:, None] - offsets, unit_start[:, None])