"""
Shared pytest fixtures for RiskLens test suite.

How to run the tests:

Run all tests:
    pytest tests/ -v

Run a specific file:
    pytest tests/test_metrics.py -v

Run a specific test:
    pytest tests/test_metrics.py::test_var_always_positive -v

Run with coverage report:
    pytest tests/ -v --cov=risk --cov=data --cov=api --cov-report=term-missing

Generate HTML coverage report:
    pytest tests/ --cov=risk --cov=data --cov=api --cov-report=html
    Then open htmlcov/index.html in browser
"""

import sys
import os
import socket
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


@pytest.fixture(autouse=True)
def _no_internet(monkeypatch):
    """Fail fast on any real network call so tests never hang on yfinance or news feeds.

    Local connections (e.g. the Redis test on 127.0.0.1) are still allowed.
    """
    real_getaddrinfo = socket.getaddrinfo

    def guarded_getaddrinfo(host, *args, **kwargs):
        if host not in _LOCAL_HOSTS:
            raise OSError(f"Network access blocked in tests: {host}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)


# Add api directory to path so tests can import the FastAPI app as `main`
api_path = os.path.join(os.path.dirname(__file__), '..', 'api')
if api_path not in sys.path:
    sys.path.insert(0, api_path)


@pytest.fixture
def sample_returns():
    """Generate sample daily returns for 5 tickers over 504 trading days (~2 years)."""
    np.random.seed(42)
    dates = pd.date_range(
        start="2022-01-01",
        periods=504,
        freq="B"
    )
    data = np.random.normal(0.0005, 0.015, (504, 5))
    df = pd.DataFrame(
        data,
        index=dates,
        columns=[
            "RELIANCE.NS", "TCS.NS",
            "HDFCBANK.NS", "INFY.NS", "^NSEI"
        ]
    )
    return df


@pytest.fixture
def sample_prices():
    """Generate sample price data for 5 tickers over 504 trading days."""
    np.random.seed(42)
    dates = pd.date_range(
        start="2022-01-01",
        periods=504,
        freq="B"
    )
    start_prices = {
        "RELIANCE.NS": 2400.0,
        "TCS.NS": 3200.0,
        "HDFCBANK.NS": 1500.0,
        "INFY.NS": 1400.0,
        "^NSEI": 17000.0
    }
    price_data = {}
    for ticker, start in start_prices.items():
        daily_returns = np.random.normal(
            0.0005, 0.015, 504
        )
        prices = start * np.cumprod(1 + daily_returns)
        price_data[ticker] = prices
    return pd.DataFrame(price_data, index=dates)


@pytest.fixture
def sample_tickers():
    """List of sample ticker symbols."""
    return ["RELIANCE.NS", "TCS.NS",
            "HDFCBANK.NS", "INFY.NS"]


@pytest.fixture
def equal_weights():
    """Equal weights array (25% each for 4 tickers)."""
    return np.array([0.25, 0.25, 0.25, 0.25])


@pytest.fixture
def sample_portfolio_df():
    """Sample portfolio DataFrame with transaction data."""
    return pd.DataFrame({
        "ticker": [
            "RELIANCE.NS", "TCS.NS",
            "HDFCBANK.NS", "INFY.NS"
        ],
        "quantity": [10, 5, 8, 12],
        "buy_price": [2400.0, 3200.0, 1500.0, 1400.0],
        "buy_date": pd.to_datetime([
            "2022-01-12", "2022-03-03",
            "2022-06-01", "2022-09-15"
        ]),
        "sell_date": [None, None, None, None],
        "sell_price": [None, None, None, None]
    })


@pytest.fixture
def sample_groww_csv(tmp_path):
    """Create a sample Groww portfolio CSV file for testing."""
    csv_content = """Symbol,Quantity,Buy Date,Buy Price,Sell Date,Sell Price
RELIANCE,10,12-Jan-2022,2400.50,,
TCS,5,03-Mar-2022,3201.00,15-Dec-2022,3800.00
INFY,8,01-Jun-2022,1398.75,,
HDFCBANK,12,15-Sep-2022,1502.30,,
"""
    csv_file = tmp_path / "portfolio.csv"
    csv_file.write_text(csv_content)
    return csv_file


@pytest.fixture
def known_returns_high_vol():
    """Generate high-volatility return series."""
    np.random.seed(99)
    return pd.Series(
        np.random.normal(0.0, 0.03, 504)
    )


@pytest.fixture
def known_returns_low_vol():
    """Generate low-volatility return series."""
    np.random.seed(99)
    return pd.Series(
        np.random.normal(0.0005, 0.005, 504)
    )
