"""Tests for evaluation metrics."""
import pytest

from src.metrics import rmse_report


def test_rmse_report_uses_both_labels() -> None:
    report = rmse_report(rul=[200, 100], pred=[125, 100], cap=125)
    assert report["rmse_capped"] == pytest.approx(0.0)
    assert report["rmse_raw"] == pytest.approx((75**2 / 2) ** 0.5)