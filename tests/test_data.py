"""Tests for loading and labeling."""
import pandas as pd
import pytest

from src.data import COLUMNS, add_rul, load_cmapss


def test_rul_counts_down_to_zero_per_unit() -> None:
    df = pd.DataFrame({"unit": [1, 1, 1, 2, 2], "cycle": [1, 2, 3, 1, 2]})
    assert add_rul(df)["rul"].tolist() == [2, 1, 0, 1, 0]


def test_capped_rul_never_exceeds_cap() -> None:
    df = pd.DataFrame({"unit": 1, "cycle": range(1, 201)})
    labeled = add_rul(df, cap=125)
    assert labeled["rul"].max() == 199
    assert labeled["rul_capped"].max() == 125
    assert labeled["rul_capped"].iloc[-1] == 0


def test_loader_rejects_wrong_column_count(tmp_path) -> None:
    path = tmp_path / "bad.txt"
    path.write_text("1 1 0.5\n")
    with pytest.raises(ValueError, match="columns"):
        load_cmapss(path)


def test_loader_rejects_missing_cycle(tmp_path) -> None:
    values = " ".join(["0.0"] * (len(COLUMNS) - 2))
    path = tmp_path / "gap.txt"
    path.write_text(f"1 1 {values}\n1 3 {values}\n")
    with pytest.raises(ValueError, match="non-consecutive"):
        load_cmapss(path)