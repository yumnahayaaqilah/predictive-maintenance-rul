"""Tests for unit-level folds."""
import pandas as pd
import pytest

from src.split import make_unit_folds


@pytest.fixture
def df() -> pd.DataFrame:
    """Ten units with different lifetimes."""
    rows = [(unit, cycle) for unit in range(1, 11) for cycle in range(1, unit + 5)]
    return pd.DataFrame(rows, columns=["unit", "cycle"])


def test_no_unit_in_both_train_and_valid(df: pd.DataFrame) -> None:
    for train_rows, valid_rows in make_unit_folds(df, n_splits=5):
        train_units = set(df["unit"].iloc[train_rows])
        valid_units = set(df["unit"].iloc[valid_rows])
        assert train_units.isdisjoint(valid_units)


def test_every_row_is_validated_exactly_once(df: pd.DataFrame) -> None:
    folds = make_unit_folds(df, n_splits=5)
    validated = sorted(row for _, valid_rows in folds for row in valid_rows)
    assert validated == list(range(len(df)))