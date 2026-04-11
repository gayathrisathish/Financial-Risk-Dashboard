"""Data fetching utilities for RiskLens."""

from __future__ import annotations

import sys
import warnings
from io import StringIO

import pandas as pd
import yfinance as yf

from utils.helpers import get_market_config


def get_price_data(tickers, start_date, end_date):
    """Fetch closing price data for input tickers and the benchmark.

    Args:
        tickers: List of NSE ticker strings with the .NS suffix.
        start_date: Start date for historical data.
        end_date: End date for historical data.

    Returns:
        pandas.DataFrame: Closing prices with dates as index.
    """
    market = get_market_config("india")
    benchmark = market["benchmark"]

    # Convert dates to strings for yfinance
    start_date_str = str(start_date)
    end_date_str = str(end_date)

    # Preserve input order and always append benchmark once.
    all_symbols = list(dict.fromkeys(list(tickers) + [benchmark]))

    close_series = []
    for symbol in all_symbols:
        try:
            # Suppress yfinance console output
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            sys.stdout = StringIO()
            sys.stderr = StringIO()
            
            try:
                data = yf.download(symbol, start=start_date_str, end=end_date_str)
            finally:
                sys.stdout = old_stdout
                sys.stderr = old_stderr

            if data.empty:
                warnings.warn(f"Skipping invalid or unavailable ticker: {symbol}")
                continue

            # Handle multi-level column index from yfinance
            if isinstance(data.columns, pd.MultiIndex):
                # Extract Close prices from multi-level columns
                if "Close" in data.columns.get_level_values(0):
                    close_col = data[("Close", symbol)]
                else:
                    warnings.warn(f"Skipping invalid or unavailable ticker: {symbol}")
                    continue
            else:
                # Single level column index
                if "Close" not in data.columns:
                    warnings.warn(f"Skipping invalid or unavailable ticker: {symbol}")
                    continue
                close_col = data["Close"]

            series = close_col.dropna()
            if series.empty:
                warnings.warn(f"Skipping invalid or unavailable ticker: {symbol}")
                continue

            close_series.append(series.rename(symbol))
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"Skipping ticker {symbol} due to error: {exc}")

    if not close_series:
        return pd.DataFrame()

    return pd.concat(close_series, axis=1).sort_index()
