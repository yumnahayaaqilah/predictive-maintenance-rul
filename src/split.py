"""Unit-level cross-validation folds."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

Fold = tuple[np.ndarray, np.ndarray]


def make_unit_folds(df: pd.DataFrame, n_splits: int) -> list[Fold]:
    """Return (train_rows, valid_rows) pairs where no unit appears in both."""
    return list(GroupKFold(n_splits=n_splits).split(df, groups=df["unit"]))