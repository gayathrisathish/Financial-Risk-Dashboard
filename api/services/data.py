"""Data access service: yfinance + Alpha Vantage with Redis caching."""

from __future__ import annotations

from datetime import datetime
import os
from typing import Dict, List, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

from cache.redis_client import get_json, set_json


ALPHA_VANTAGE_URL = "https://www.alphavantage.co/query"
MARKET_TZ = ZoneInfo("Asia/Kolkata")
BENCHMARK_TICKER = "^NSEI"


def is_market_open_ist(now: datetime | None = None) -> bool:
    """Check NSE market hours: Mon-Fri, 9:15 to 15:30 IST."""
    now_ist = now.astimezone(MARKET_TZ) if now is not None else datetime.now(MARKET_TZ)
    if now_ist.weekday() > 4:
        return False
    hhmm = now_ist.hour * 60 + now_ist.minute
    return (9 * 60 + 15) <= hhmm <= (15 * 60 + 30)


def _fetch_close_series(ticker: str, start: str, end: str) -> pd.Series:
    data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    if data.empty:
        return pd.Series(dtype=float)
    if isinstance(data.columns, pd.MultiIndex):
        if "Close" not in data.columns.get_level_values(0):
            return pd.Series(dtype=float)
        close = data.xs("Close", axis=1, level=0)
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
    else:
        if "Close" not in data.columns:
            return pd.Series(dtype=float)
        close = data["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
    close = pd.Series(close).dropna()
    close.name = ticker
    return close


def get_price_data(
    tickers: List[str],
    start: str,
    end: str,
    redis_client=None,
) -> pd.DataFrame:
    """Fetch close prices with Redis caching for each symbol."""
    symbols = list(dict.fromkeys([*tickers, BENCHMARK_TICKER]))
    series_list = []

    for symbol in symbols:
        key = f"prices:{symbol}:{start}:{end}"
        cached = get_json(redis_client, key)
        if isinstance(cached, dict) and cached.get("index") and cached.get("values"):
            idx = pd.to_datetime(cached["index"])
            ser = pd.Series(cached["values"], index=idx, name=symbol, dtype=float).dropna()
            if not ser.empty:
                series_list.append(ser)
                continue

        ser = _fetch_close_series(symbol, start, end)
        if ser.empty:
            continue
        series_list.append(ser)
        set_json(
            redis_client,
            key,
            {"index": [d.strftime("%Y-%m-%d") for d in ser.index], "values": [float(v) for v in ser.values]},
            ttl_seconds=6 * 3600,
        )

    if not series_list:
        return pd.DataFrame()
    return pd.concat(series_list, axis=1).sort_index()


def _live_price_alpha_vantage(ticker: str, api_key: str) -> float | None:
    symbol = ticker[:-3] if ticker.endswith(".NS") else ticker
    try:
        res = requests.get(
            ALPHA_VANTAGE_URL,
            params={"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": api_key},
            timeout=15,
        )
        res.raise_for_status()
        payload = res.json()
        if "Global Quote" not in payload or not payload["Global Quote"]:
            return None
        price = float(payload["Global Quote"].get("05. price", "nan"))
        if price != price:
            return None
        return price
    except Exception:
        return None


def _last_close_price_yf(ticker: str) -> float | None:
    try:
        hist = yf.download(ticker, period="7d", progress=False, auto_adjust=False)
        if hist.empty or "Close" not in hist.columns:
            return None
        close = hist["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = pd.Series(close).dropna()
        if close.empty:
            return None
        return float(close.iloc[-1])
    except Exception:
        return None


def get_live_price(ticker: str, redis_client=None) -> Tuple[float | None, str]:
    """Get live price with Redis + Alpha Vantage fallback chain."""
    market_open = is_market_open_ist()
    key = f"live:{ticker}"

    if market_open:
        cached = get_json(redis_client, key)
        if isinstance(cached, dict) and "price" in cached:
            return float(cached["price"]), "live"

        api_key = os.getenv("ALPHA_VANTAGE_API_KEY", "").strip()
        if api_key:
            price = _live_price_alpha_vantage(ticker, api_key)
            if price is not None:
                set_json(redis_client, key, {"price": float(price)}, ttl_seconds=60)
                return float(price), "live"

    close = _last_close_price_yf(ticker)
    if close is None:
        return None, "close"
    return float(close), "close"


def get_live_prices(tickers: List[str], redis_client=None) -> Tuple[Dict[str, float], str]:
    """Get current prices for multiple symbols and a source flag."""
    prices: Dict[str, float] = {}
    used_live = False

    for ticker in tickers:
        price, source = get_live_price(ticker, redis_client=redis_client)
        if price is None:
            continue
        prices[ticker] = float(price)
        if source == "live":
            used_live = True

    return prices, ("live" if used_live else "close")
