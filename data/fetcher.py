"""Data fetching utilities for RiskLens."""

from __future__ import annotations

from datetime import datetime, time
import sys
import time as time_module
import warnings
from io import StringIO

import pandas as pd
import pytz
import requests
import streamlit as st
import yfinance as yf

from utils.helpers import ALPHA_VANTAGE_FREE_LIMIT, ALPHA_VANTAGE_RATE_LIMIT, get_market_config


ALPHA_VANTAGE_URL = "https://www.alphavantage.co/query"


def _parse_hhmm(value: str) -> time:
    """Parse HH:MM text to a time object with safe defaults."""
    try:
        hh, mm = str(value).split(":", maxsplit=1)
        return time(int(hh), int(mm))
    except Exception:
        return time(9, 30)


def is_market_open(market_config: dict | None = None) -> bool:
    """Return True when selected market is open during local exchange hours."""
    market = market_config or get_market_config()
    tz_name = market.get("timezone", "Asia/Kolkata")
    now_local = datetime.now(pytz.timezone(tz_name))

    if now_local.weekday() > 4:
        return False

    hours = market.get("market_hours", {})
    market_start = _parse_hhmm(hours.get("start", "09:30"))
    market_end = _parse_hhmm(hours.get("end", "16:00"))
    current_time = now_local.time()
    return market_start <= current_time <= market_end


def get_live_price_alpha_vantage(ticker, api_key):
    """Fetch a live quote from Alpha Vantage GLOBAL_QUOTE endpoint."""
    if not api_key:
        return None

    symbol = ticker[:-3] if ticker.endswith(".NS") else ticker
    params = {
        "function": "GLOBAL_QUOTE",
        "symbol": symbol,
        "apikey": api_key,
    }

    try:
        response = requests.get(ALPHA_VANTAGE_URL, params=params, timeout=15)
        response.raise_for_status()
        payload = response.json()

        if "Note" in payload or "Information" in payload:
            warnings.warn("Alpha Vantage rate limit reached. Falling back to yfinance only.")
            return None
        if "Error Message" in payload:
            warnings.warn(f"Alpha Vantage symbol error for {ticker}: {payload['Error Message']}")
            return None

        quote = payload.get("Global Quote", {})
        if not quote:
            return None

        price = float(quote.get("05. price", "nan"))
        change = float(quote.get("09. change", "nan"))
        change_pct_str = quote.get("10. change percent", "0").replace("%", "")
        change_pct = float(change_pct_str)
        volume = float(quote.get("06. volume", "0"))
        latest_trading_day = quote.get("07. latest trading day", "")

        if pd.isna(price):
            return None

        return {
            "price": price,
            "change": change,
            "change_pct": change_pct,
            "volume": volume,
            "latest_trading_day": latest_trading_day,
        }
    except Exception as exc:  # pragma: no cover
        warnings.warn(f"Alpha Vantage request failed for {ticker}: {exc}")
        return None


def get_live_prices(tickers, api_key):
    """Fetch live prices for multiple tickers with free-tier pacing."""
    rows = []
    max_calls = min(len(tickers), ALPHA_VANTAGE_FREE_LIMIT)

    for idx, ticker in enumerate(list(tickers)[:max_calls]):
        quote = get_live_price_alpha_vantage(ticker, api_key)
        if quote is not None:
            rows.append(
                {
                    "ticker": ticker,
                    "price": quote["price"],
                    "change": quote["change"],
                    "change_pct": quote["change_pct"],
                    "latest_trading_day": quote["latest_trading_day"],
                }
            )

        # Free tier is 5 calls/min; sleep 12s between calls.
        if idx < max_calls - 1 and ALPHA_VANTAGE_RATE_LIMIT <= 5:
            time_module.sleep(12)

    return pd.DataFrame(rows)


def get_price_data(
    tickers,
    start_date,
    end_date,
    api_key=None,
    benchmark_ticker=None,
    market_key=None,
):
    """Fetch closing price data for input tickers and the benchmark.

    Args:
        tickers: List of ticker symbols.
        start_date: Start date for historical data.
        end_date: End date for historical data.

    Returns:
        pandas.DataFrame: Closing prices with dates as index.
    """
    market = get_market_config(market_key or "India (NSE)")
    benchmark = benchmark_ticker or market["benchmark"]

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

    prices = pd.concat(close_series, axis=1).sort_index()

    if api_key and is_market_open(market):
        for symbol in prices.columns:
            live_quote = get_live_price_alpha_vantage(symbol, api_key)
            if live_quote is None:
                continue

            latest_day = live_quote.get("latest_trading_day")
            if not latest_day:
                continue

            try:
                live_date = pd.to_datetime(latest_day)
            except Exception:
                continue

            prices.loc[live_date, symbol] = float(live_quote["price"])

        prices = prices.sort_index()

    return prices


STRESS_PERIODS = {
    "2008 Global Financial Crisis": {
        "start": "2008-09-01",
        "end": "2009-03-31",
        "description": "Lehman Brothers collapse — global markets fell 50%+ peak to trough"
    },
    "2020 COVID Crash": {
        "start": "2020-01-15",
        "end": "2020-04-30",
        "description": "Global pandemic panic — Nifty 50 fell 38% in 6 weeks"
    },
    "2022 Rate Hike Selloff": {
        "start": "2022-01-01",
        "end": "2022-06-30",
        "description": "US Fed aggressive rate hikes — IT and growth stocks fell hardest"
    },
    "2016 Demonetisation Shock": {
        "start": "2016-11-08",
        "end": "2017-02-28",
        "description": "India-specific — overnight currency ban caused sharp market correction"
    },
    "2015 China Market Crash": {
        "start": "2015-06-01",
        "end": "2015-09-30",
        "description": "Chinese market bubble burst — triggered global emerging market selloff"
    }
}


@st.cache_data(show_spinner=False)
def get_sector_info(tickers):
    """Fetch sector and industry metadata for each ticker."""
    rows = []
    for ticker in list(dict.fromkeys(tickers)):
        try:
            info = yf.Ticker(ticker).info or {}
            sector = info.get("sector") or "Unknown"
            industry = info.get("industry") or "Unknown"
        except Exception:
            sector = "Unknown"
            industry = "Unknown"

        rows.append(
            {
                "ticker": str(ticker),
                "sector": str(sector),
                "industry": str(industry),
            }
        )

    return pd.DataFrame(rows, columns=["ticker", "sector", "industry"])
