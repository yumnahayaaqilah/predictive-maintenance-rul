"""Tests for evaluation metrics."""
import numpy as np
import pytest

from src.metrics import nasa_penalty, rmse_report, score_report


def test_rmse_report_uses_both_labels() -> None:
    report = rmse_report(rul=[200, 100], pred=[125, 100], cap=125)
    assert report["rmse_capped"] == pytest.approx(0.0)
    assert report["rmse_raw"] == pytest.approx((75**2 / 2) ** 0.5)

def test_nasa_penalty_matches_hand_calculation() -> None:
    penalty = nasa_penalty(label=[50, 50, 50], pred=[60, 37, 50])
    assert penalty == pytest.approx([np.e - 1, np.e - 1, 0.0])


def test_late_prediction_costs_more_than_early() -> None:
    early, late = nasa_penalty(label=[50, 50], pred=[30, 70])
    assert late > early


def test_score_report_uses_capped_label() -> None:
    report = score_report(rul=[200, 100], pred=[125, 100], cap=125)
    assert report["mae_capped"] == pytest.approx(0.0)
    assert report["nasa_mean"] == pytest.approx(0.0)