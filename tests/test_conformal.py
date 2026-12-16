"""Tests for conformal prediction intervals."""
import numpy as np
import pytest

from src.conformal import cross_fit_intervals, fit_half_widths, predict_interval


def test_half_width_matches_hand_calculation() -> None:
    errors = np.array([2, 3, 3, 5, 6, 7, 8, 9, 12, 20], dtype=float)
    pred = np.full(10, 10.0)
    # rank = ceil(11 * 0.8) = 9, so the 9th smallest error
    assert fit_half_widths(pred + errors, pred, edges=[], coverage=0.8) == pytest.approx([12])


def test_each_group_gets_its_own_width() -> None:
    pred = np.repeat([10.0, 60.0], 20)
    label = pred + np.repeat([2.0, 15.0], 20)
    assert fit_half_widths(label, pred, edges=[25], coverage=0.9) == pytest.approx([2, 15])


def test_bounds_stay_between_zero_and_cap() -> None:
    lower, upper = predict_interval(np.array([3.0, 120.0]), [25], np.array([5.0, 10.0]), cap=125)
    assert lower.tolist() == [0.0, 110.0]
    assert upper.tolist() == [8.0, 125.0]


def test_too_few_rows_raises() -> None:
    with pytest.raises(ValueError, match="too few"):
        fit_half_widths(np.ones(5), np.ones(5), edges=[], coverage=0.9)


def test_fold_does_not_use_its_own_errors() -> None:
    pred = np.full(40, 50.0)
    label = np.concatenate([np.full(20, 51.0), np.full(20, 70.0)])
    first, second = np.arange(20), np.arange(20, 40)
    lower, _ = cross_fit_intervals(label, pred, [(second, first), (first, second)], [], 0.9, 125)
    assert lower[0] == pytest.approx(30.0)
    assert lower[-1] == pytest.approx(49.0)
