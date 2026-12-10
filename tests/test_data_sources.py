"""
Tests for the data layer: yfinance price fetching, Alpha Vantage quotes,
the API's Redis-cached data service, Google News headlines, keyword
sentiment, and ticker mapping. All network calls are mocked.
"""

import numpy as np
import pandas as pd
import pytest

import data.fetcher as fetcher
import data.sentiment as sentiment
from services import data as api_data
from utils.helpers import get_market_config, map_name_to_symbol


def _yf_frame(values, multi_symbol=None):
    idx = pd.bdate_range("2024-01-01", periods=len(values))
    df = pd.DataFrame({"Close": values, "Open": values}, index=idx)
    if multi_symbol:
        df.columns = pd.MultiIndex.from_product([df.columns, [multi_symbol]])
        df = df.reorder_levels([0, 1], axis=1)
    return df


class FakeRedis:
    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def setex(self, key, ttl, value):
        self.store[key] = value


class FakeResponse:
    def __init__(self, payload=None, content=b""):
        self._payload = payload
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


# ---------------------------------------------------------------------------
# data/fetcher.py
# ---------------------------------------------------------------------------

def test_fetcher_price_data_handles_both_yfinance_shapes(monkeypatch):
    frames = {
        "INFY.NS": _yf_frame([100.0, 101.0, 102.0]),
        "TCS.NS": _yf_frame([3000.0, 3010.0, 3020.0], multi_symbol="TCS.NS"),
        "^NSEI": _yf_frame([20000.0, 20100.0, 20200.0]),
        "BAD.NS": pd.DataFrame(),
    }
    monkeypatch.setattr(fetcher.yf, "download", lambda symbol, **kw: frames[symbol])
    prices = fetcher.get_price_data(["INFY.NS", "TCS.NS", "BAD.NS"], "2024-01-01", "2024-02-01")
    assert list(prices.columns) == ["INFY.NS", "TCS.NS", "^NSEI"]
    assert prices["TCS.NS"].iloc[-1] == 3020.0


def test_fetcher_price_data_all_missing(monkeypatch):
    monkeypatch.setattr(fetcher.yf, "download", lambda symbol, **kw: pd.DataFrame())
    assert fetcher.get_price_data(["X.NS"], "2024-01-01", "2024-02-01").empty


def test_alpha_vantage_quote_parsed(monkeypatch):
    payload = {"Global Quote": {
        "05. price": "2890.5", "09. change": "12.0", "10. change percent": "0.42%",
        "06. volume": "1000", "07. latest trading day": "2024-06-03",
    }}
    seen = {}

    def fake_get(url, params, timeout):
        seen.update(params)
        return FakeResponse(payload)

    monkeypatch.setattr(fetcher.requests, "get", fake_get)
    quote = fetcher.get_live_price_alpha_vantage("RELIANCE.NS", "key")
    assert seen["symbol"] == "RELIANCE"
    assert quote["price"] == 2890.5
    assert quote["change_pct"] == pytest.approx(0.42)


@pytest.mark.parametrize("payload", [
    {"Note": "rate limit"},
    {"Information": "daily limit"},
    {"Error Message": "bad symbol"},
    {"Global Quote": {}},
])
def test_alpha_vantage_quote_failures_return_none(monkeypatch, payload):
    monkeypatch.setattr(fetcher.requests, "get", lambda *a, **k: FakeResponse(payload))
    with pytest.warns(UserWarning) if "Global Quote" not in payload else _nullcontext():
        assert fetcher.get_live_price_alpha_vantage("X.NS", "key") is None


def test_alpha_vantage_without_key_skips_request(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("should not call the API without a key")

    monkeypatch.setattr(fetcher.requests, "get", boom)
    assert fetcher.get_live_price_alpha_vantage("X.NS", "") is None


def test_live_prices_respect_free_tier_pacing(monkeypatch):
    sleeps = []
    monkeypatch.setattr(fetcher.time_module, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(
        fetcher,
        "get_live_price_alpha_vantage",
        lambda t, k: {"price": 1.0, "change": 0.0, "change_pct": 0.0, "latest_trading_day": "2024-06-03"},
    )
    df = fetcher.get_live_prices(["A", "B", "C"], "key")
    assert list(df["ticker"]) == ["A", "B", "C"]
    assert sleeps == [12, 12]  # 5 calls/min -> 12s between calls


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# ---------------------------------------------------------------------------
# api/services/data.py (Redis-cached)
# ---------------------------------------------------------------------------

def test_api_price_data_is_cached(monkeypatch):
    calls = []

    def fake_download(symbol, **kw):
        calls.append(symbol)
        return _yf_frame([10.0, 11.0, 12.0])

    monkeypatch.setattr(api_data.yf, "download", fake_download)
    redis = FakeRedis()
    first = api_data.get_price_data(["INFY.NS"], "2024-01-01", "2024-02-01", redis_client=redis)
    second = api_data.get_price_data(["INFY.NS"], "2024-01-01", "2024-02-01", redis_client=redis)
    assert sorted(calls) == ["INFY.NS", "^NSEI"]  # second call served from Redis
    pd.testing.assert_frame_equal(first, second, check_freq=False)


def test_api_live_price_uses_alpha_vantage_when_market_open(monkeypatch):
    monkeypatch.setattr(api_data, "is_market_open_ist", lambda now=None: True)
    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "key")
    monkeypatch.setattr(api_data, "_live_price_alpha_vantage", lambda t, k: 2890.0)
    redis = FakeRedis()
    assert api_data.get_live_price("RELIANCE.NS", redis_client=redis) == (2890.0, "live")

    # Second lookup within the TTL comes from Redis
    monkeypatch.setattr(api_data, "_live_price_alpha_vantage", lambda t, k: 1 / 0)
    assert api_data.get_live_price("RELIANCE.NS", redis_client=redis) == (2890.0, "live")


def test_api_live_price_falls_back_to_last_close(monkeypatch):
    monkeypatch.setattr(api_data, "is_market_open_ist", lambda now=None: False)
    monkeypatch.setattr(api_data.yf, "download", lambda *a, **k: _yf_frame([100.0, 105.0]))
    assert api_data.get_live_price("INFY.NS") == (105.0, "close")


def test_api_market_hours():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ist = ZoneInfo("Asia/Kolkata")
    assert api_data.is_market_open_ist(datetime(2024, 6, 3, 10, 0, tzinfo=ist)) is True   # Monday
    assert api_data.is_market_open_ist(datetime(2024, 6, 3, 16, 0, tzinfo=ist)) is False  # after close
    assert api_data.is_market_open_ist(datetime(2024, 6, 8, 10, 0, tzinfo=ist)) is False  # Saturday


# ---------------------------------------------------------------------------
# data/sentiment.py
# ---------------------------------------------------------------------------

RSS = b"""<?xml version="1.0"?>
<rss><channel>
<item><title>Infosys shares surge on strong results</title><pubDate>Mon, 03 Jun 2024</pubDate>
<source>Mint</source><link>https://example.com/1</link></item>
<item><title>Infosys stock falls after downgrade</title><pubDate>Mon, 03 Jun 2024</pubDate>
<source>ET</source><link>https://example.com/2</link></item>
</channel></rss>"""


def test_fetch_news_headlines_parses_rss(monkeypatch):
    import feedparser

    monkeypatch.setattr(feedparser, "parse", lambda url: type("F", (), {"entries": []})())
    monkeypatch.setattr(sentiment.yf, "Ticker", lambda t: type("T", (), {"info": {"longName": "Infosys Limited"}})())
    seen = []

    def fake_get(url, headers, timeout):
        seen.append(url)
        return FakeResponse(content=RSS)

    monkeypatch.setattr(sentiment.requests, "get", fake_get)
    headlines = sentiment.fetch_news_headlines("INFY.NS")
    assert [h["title"] for h in headlines][:1] == ["Infosys shares surge on strong results"]
    assert headlines[1]["source"] == "ET"
    assert "Infosys+Limited" in seen[0]


@pytest.mark.parametrize("text, label", [
    ("Reliance shares gain 3%", "positive"),
    ("Infosys stock falls after results", "negative"),
    ("Rupee weakens against dollar", "neutral"),      # "against" is not "gain"
    ("Enterprise software spending update", "neutral"),  # "enterprise" is not "rise"
    ("Board meeting scheduled for Friday", "neutral"),
])
def test_keyword_sentiment_matches_whole_words(text, label):
    assert sentiment._keyword_sentiment(text)["label"] == label


def test_stock_sentiment_uses_keyword_fallback_without_finbert(monkeypatch):
    monkeypatch.setattr(sentiment, "fetch_news_headlines", lambda t, max_headlines=10: [
        {"title": "TCS shares plunge as profit drops"},
        {"title": "TCS sees weak quarter"},
    ])
    monkeypatch.setattr(sentiment, "load_finbert", lambda: (None, None))
    result = sentiment.analyse_stock_sentiment("TCS.NS")
    assert result["model_used"] == "keyword_fallback"
    assert result["overall_label"] == "negative"
    assert result["headline_count"] == 2


def test_stock_sentiment_mutual_fund_is_not_scored():
    result = sentiment.analyse_stock_sentiment("GROWWAMC-NIFTY")
    assert result["model_used"] == "mutual_fund_na"


def test_stock_sentiment_no_headlines_is_neutral(monkeypatch):
    monkeypatch.setattr(sentiment, "fetch_news_headlines", lambda t, max_headlines=10: [])
    assert sentiment.analyse_stock_sentiment("XYZ.NS")["overall_label"] == "neutral"


def test_portfolio_sentiment_aggregates(monkeypatch):
    fake = {
        "A.NS": {"overall_label": "negative", "avg_positive": 0.1, "avg_negative": 0.8, "avg_neutral": 0.1, "headline_count": 3},
        "B.NS": {"overall_label": "positive", "avg_positive": 0.7, "avg_negative": 0.1, "avg_neutral": 0.2, "headline_count": 3},
    }
    monkeypatch.setattr(sentiment, "analyse_stock_sentiment", lambda t: fake[t])
    monkeypatch.setattr(sentiment.time, "sleep", lambda s: None)
    result = sentiment.analyse_portfolio_sentiment(["A.NS", "B.NS"])
    assert result["most_negative_stock"] == "A.NS"
    assert result["most_positive_stock"] == "B.NS"
    assert result["negative_count"] == 1 and result["positive_count"] == 1


# ---------------------------------------------------------------------------
# utils/helpers.py
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("RELIANCE", "RELIANCE.NS"),
    ("infy.ns", "INFY.NS"),
    ("^NSEI", "^NSEI"),
    ("GOLDBEES", "GOLDBEES.NS"),
    ("", None),
    (None, None),
])
def test_map_name_to_symbol(raw, expected):
    assert map_name_to_symbol(raw) == expected


def test_market_config_defaults_to_india():
    assert get_market_config("Nowhere")["benchmark"] == "^NSEI"
