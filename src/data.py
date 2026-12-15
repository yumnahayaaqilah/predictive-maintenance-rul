"""Loading and labeling NASA C-MAPSS data."""
from pathlib import Path

import pandas as pd

SETTING_COLS = [f"setting{i}" for i in range(1, 4)]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTING_COLS + SENSOR_COLS


def load_cmapss(path: str | Path) -> pd.DataFrame:
    """Load one train/test file and validate its schema."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{path}: expected {len(COLUMNS)} columns, got {df.shape[1]}")
    df.columns = COLUMNS
    df[["unit", "cycle"]] = df[["unit", "cycle"]].astype(int)
    _check_cycles(df, path)
    return df


def _check_cycles(df: pd.DataFrame, path) -> None:
    """Each unit must start at cycle 1 and increase by exactly 1."""
    for unit, g in df.groupby("unit"):
        cycles = g["cycle"].to_numpy()
        if cycles[0] != 1 or (len(cycles) > 1 and not (pd.Series(cycles).diff().dropna() == 1).all()):
            raise ValueError(f"{path}: unit {unit} has non-consecutive cycles")


def load_subset(raw_dir: str | Path, subset: str = "FD001"):
    """Return train, test, and true RUL for the test units."""
    raw_dir = Path(raw_dir)
    train = load_cmapss(raw_dir / f"train_{subset}.txt")
    test = load_cmapss(raw_dir / f"test_{subset}.txt")
    rul = pd.read_csv(raw_dir / f"RUL_{subset}.txt", sep=r"\s+", header=None, names=["rul"])
    rul["unit"] = range(1, len(rul) + 1)
    if len(rul) != test["unit"].nunique():
        raise ValueError("RUL file length does not match number of test units")
    return train, test, rul


def add_rul(df: pd.DataFrame, cap: int | None = None) -> pd.DataFrame:
    """Add RUL = last cycle of the unit - current cycle. Optionally add a capped version."""
    out = df.copy()
    out["rul"] = out.groupby("unit")["cycle"].transform("max") - out["cycle"]
    if cap is not None:
        out["rul_capped"] = out["rul"].clip(upper=cap)
    return out