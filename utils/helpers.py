"""Utility helpers and market configuration for RiskLens."""

MARKETS = {
    "india": {
        "name": "India",
        "default_tickers": ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS"],
        "ticker_suffix": ".NS",
        "benchmark": "^NSEI",
        "currency": "INR",
        "currency_symbol": "₹",
        "risk_free_rate": 0.065,
        "exchanges": ["NSE", "BSE"],
    }
}


def get_market_config(market_key="india"):
    """Return configuration for the selected market."""
    return MARKETS.get(market_key, MARKETS["india"])
