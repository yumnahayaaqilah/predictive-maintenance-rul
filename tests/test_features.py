"""Tests for rolling features."""
import pandas as pd
import pytest

from src.features import build_features


@pytest.fixture
def df() -> pd.DataFrame:
    """Two units: one sensor rises by 2 per cycle, the other falls by 1."""
    return pd.DataFrame(
        {
            "unit": [1] * 5 + [2] * 5,
            "cycle": [1, 2, 3, 4, 5] * 2,
            "s2": [10.0, 12.0, 14.0, 16.0, 18.0, 50.0, 49.0, 48.0, 47.0, 46.0],
        }
    )


def test_values_match_hand_calculation(df: pd.DataFrame) -> None:
    features = build_features(df, ["s2"], [3])
    assert features["s2_mean3"].iloc[4] == pytest.approx((14 + 16 + 18) / 3)
    assert features["s2_slope3"].iloc[4] == pytest.approx(2.0)
    assert features["s2_slope3"].iloc[9] == pytest.approx(-1.0)


def test_window_does_not_cross_units(df: pd.DataFrame) -> None:
    features = build_features(df, ["s2"], [3])
    assert features["s2_mean3"].iloc[5] == pytest.approx(50.0)


def test_future_cycles_do_not_change_features(df: pd.DataFrame) -> None:
    full = build_features(df, ["s2"], [3])
    past_only = build_features(df[df["cycle"] <= 3], ["s2"], [3])
    pd.testing.assert_frame_equal(full.loc[past_only.index], past_only)