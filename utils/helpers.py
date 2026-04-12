"""Utility helpers and market configuration for RiskLens."""

import re

ALPHA_VANTAGE_FREE_LIMIT = 25
ALPHA_VANTAGE_RATE_LIMIT = 5

SYMBOL_ALIASES = {
    "ICICIBANKLTD": "ICICIBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "HINDUSTANCOPPERLTD": "HINDCOPPER.NS",
    "HINDUSTANCOPPER": "HINDCOPPER.NS",
    "ICICIPRUDENTIALAMCLTD": "ICICIPRULI.NS",
    "ICICIPRUDENTIALAMC": "ICICIPRULI.NS",
    "HDFCGOLDETF": "HDFCGOLD.NS",
    "NIPPONAMCNETFSILVER": "SILVERBEES.NS",
    "NIPPONNETFSILVER": "SILVERBEES.NS",
    "GOLDBEES": "GOLDBEES.NS",
    "SILVERBEES": "SILVERBEES.NS",
    "NIFTYBEES": "NIFTYBEES.NS",
    "BANKBEES": "BANKBEES.NS",
    "JUNIORBEES": "JUNIORBEES.NS",
    "ITBEES": "ITBEES.NS",
    "PSUBNKBEES": "PSUBNKBEES.NS",
    "AUTOBEES": "AUTOBEES.NS",
    "PHARMABEES": "PHARMABEES.NS",
    "CPSEETF": "CPSEETF.NS",
    "MON100": "MON100.NS",
    "MAFANG": "MAFANG.NS",
}

MARKETS = {
    "India (NSE)": {
        "name": "India",
        "default_tickers": ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS"],
        "ticker_suffix": ".NS",
        "benchmark": "^NSEI",
        "benchmark_name": "Nifty 50",
        "currency": "INR",
        "currency_symbol": "₹",
        "risk_free_rate": 0.065,
        "starting_value": 100000.0,
        "timezone": "Asia/Kolkata",
        "market_hours": {"start": "09:15", "end": "15:30"},
        "exchanges": ["NSE", "BSE"],
    },
    "USA (S&P 500)": {
        "name": "USA",
        "default_tickers": ["AAPL", "MSFT", "GOOGL", "NVDA"],
        "ticker_suffix": "",
        "benchmark": "^GSPC",
        "benchmark_name": "S&P 500",
        "currency": "USD",
        "currency_symbol": "$",
        "risk_free_rate": 0.045,
        "starting_value": 10000.0,
        "timezone": "America/New_York",
        "market_hours": {"start": "09:30", "end": "16:00"},
        "exchanges": ["NYSE", "NASDAQ"],
    },
}


def get_market_config(market_key="India (NSE)"):
    """Return configuration for the selected market."""
    return MARKETS.get(market_key, MARKETS["India (NSE)"])


def map_name_to_symbol(value: str) -> str | None:
    """Map name-like Groww instrument values to exchange symbols where possible."""
    if value is None:
        return None

    raw = str(value).strip().upper()
    if not raw:
        return None

    # Already symbol-like.
    if raw.startswith("^") or raw.endswith(".NS") or raw.endswith(".BO"):
        return raw

    normalized = re.sub(r"[^A-Z0-9]+", "", raw)
    if normalized in SYMBOL_ALIASES:
        return SYMBOL_ALIASES[normalized]

    # Try compacting common company suffixes and mapping.
    compact = (
        normalized.replace("LIMITED", "")
        .replace("LTD", "")
        .replace("COMPANY", "")
    )
    if compact in SYMBOL_ALIASES:
        return SYMBOL_ALIASES[compact]

    # If it already looks like a clean ticker token, assume NSE suffix.
    if re.fullmatch(r"[A-Z][A-Z0-9]{1,14}", raw):
        return f"{raw}.NS"
    if re.fullmatch(r"[A-Z][A-Z0-9]{1,14}", compact):
        return f"{compact}.NS"

    # ETF keyword heuristics for obvious exchange-traded names.
    if normalized in {"GOLDBEES", "GOLDBEESNS"}:
        return "GOLDBEES.NS"
    if normalized in {"SILVERBEES", "SILVERBEESNS"}:
        return "SILVERBEES.NS"
    if "NIFTY" in normalized and "BANK" in normalized:
        return "BANKBEES.NS"
    if "NIFTY" in normalized:
        return "NIFTYBEES.NS"
    if "NASDAQ" in normalized or "MON100" in normalized:
        return "MON100.NS"
    if "FANG" in normalized:
        return "MAFANG.NS"

    return None
