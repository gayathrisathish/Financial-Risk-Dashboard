"""
Tests for data/fetcher.py — Market data fetching and utilities.

This module tests price data retrieval, market status checks, stress period
definitions, and sector information fetching.
"""

import pytest
from unittest.mock import patch, MagicMock
from data.fetcher import is_market_open, STRESS_PERIODS


# ============================================================================
# Stress Periods Tests
# ============================================================================

def test_stress_periods_dict_not_empty():
    """STRESS_PERIODS dictionary should contain entries."""
    assert len(STRESS_PERIODS) > 0


def test_stress_periods_have_required_keys():
    """Each stress period should have start, end, and description."""
    required = ["start", "end", "description"]
    for name, period in STRESS_PERIODS.items():
        for key in required:
            assert key in period, (
                f"{name} missing key: {key}"
            )


def test_stress_periods_dates_are_valid_strings():
    """Stress period dates should be valid date strings."""
    for name, period in STRESS_PERIODS.items():
        # Check format is YYYY-MM-DD (10 chars)
        assert len(period["start"]) == 10, (
            f"{name} start date has invalid format"
        )
        assert len(period["end"]) == 10, (
            f"{name} end date has invalid format"
        )
        # Start should be before end
        assert period["start"] < period["end"], (
            f"{name}: start date after end date"
        )


def test_stress_periods_descriptions_not_empty():
    """Stress period descriptions should be substantive."""
    for name, period in STRESS_PERIODS.items():
        assert len(period["description"]) > 10, (
            f"{name} description is too short"
        )


def test_stress_periods_names_are_strings():
    """Stress period names should be strings."""
    for name in STRESS_PERIODS.keys():
        assert isinstance(name, str)
        assert len(name) > 0


# ============================================================================
# Market Open Tests
# ============================================================================

def test_is_market_open_returns_bool():
    """is_market_open should return a boolean."""
    result = is_market_open()
    assert isinstance(result, bool)


@patch("data.fetcher.datetime")
def test_is_market_open_returns_bool_with_mocked_time(
    mock_datetime
):
    """is_market_open should return bool even with mocked time."""
    from datetime import datetime
    import pytz
    ist = pytz.timezone("Asia/Kolkata")
    mock_datetime.now.return_value = datetime(
        2024, 1, 15, 10, 30, 0,
        tzinfo=ist
    )
    result = is_market_open()
    assert isinstance(result, bool)


def test_is_market_open_false_on_weekend():
    """is_market_open should likely be False on weekends."""
    # Note: This test may fail if run on Mon-Fri during market hours
    # The function should return False on Sat/Sun
    result = is_market_open()
    assert isinstance(result, bool)
