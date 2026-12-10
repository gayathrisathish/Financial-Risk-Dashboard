"""
Tests for the FastAPI service in api/.

Market data calls are replaced with synthetic prices, so these tests run
offline and finish in a couple of seconds.
"""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import main
from cache import redis_client as cache
from risk.metrics import calculate_alpha, calculate_returns
from services import data as data_service


TICKERS = ["RELIANCE.NS", "TCS.NS"]


class FakeRedis:
    """Tiny in-memory stand-in for redis.Redis."""

    def __init__(self):
        self.store = {}

    def ping(self):
        return True

    def get(self, key):
        return self.store.get(key)

    def setex(self, key, ttl, value):
        self.store[key] = value


def _synthetic_prices(tickers, start=None, end=None, redis_client=None):
    rng = np.random.default_rng(11)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=800)
    market = rng.normal(0.0004, 0.01, len(idx))
    cols = {}
    for i, t in enumerate(dict.fromkeys([*tickers, "^NSEI"])):
        if t == "^NSEI":
            r = market
        else:
            r = (0.6 + 0.4 * i) * market + rng.normal(0.0002, 0.012, len(idx))
        cols[t] = 1000 * np.cumprod(1 + r)
    return pd.DataFrame(cols, index=idx)


@pytest.fixture
def client(monkeypatch):
    calls = {"prices": 0}

    def fake_prices(*args, **kwargs):
        calls["prices"] += 1
        return _synthetic_prices(kwargs.get("tickers", args[0] if args else []))

    monkeypatch.setattr(data_service, "get_price_data", fake_prices)
    monkeypatch.setattr(
        data_service,
        "get_live_prices",
        lambda tickers, redis_client=None: ({t: 1234.5 for t in tickers}, "close"),
    )
    main.app.state.redis_client = None
    test_client = TestClient(main.app)
    test_client.calls = calls
    return test_client


def _holdings_payload():
    return {
        "holdings": [
            {"ticker": "RELIANCE.NS", "quantity": 10, "buy_price": 2400, "buy_date": "2023-01-10"},
            {"ticker": "TCS.NS", "quantity": 5, "buy_price": 3300, "buy_date": "2023-03-01"},
        ]
    }


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

def test_health_reports_redis_down_without_client(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"service": "ok", "redis": "down"}


def test_health_reports_redis_up(client):
    main.app.state.redis_client = FakeRedis()
    assert client.get("/health").json()["redis"] == "up"


# ---------------------------------------------------------------------------
# /analyse
# ---------------------------------------------------------------------------

def test_analyse_returns_full_report(client):
    resp = client.post("/analyse", json=_holdings_payload())
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert 0 <= body["risklens_score"] <= 100
    assert body["verdict"] in {"Low Risk", "Moderate Risk", "High Risk"}
    assert body["historical_var"] > 0
    assert body["monte_carlo_var"] > 0
    assert 0 < body["beta"] < 3
    assert set(body["per_stock_drawdown"]) == set(TICKERS)
    assert body["live_prices"] == {"RELIANCE.NS": 1234.5, "TCS.NS": 1234.5}


def test_analyse_rejects_empty_holdings(client):
    resp = client.post("/analyse", json={"holdings": []})
    assert resp.status_code == 400


def test_analyse_uses_redis_cache_on_second_call(client):
    main.app.state.redis_client = FakeRedis()
    first = client.post("/analyse", json=_holdings_payload())
    second = client.post("/analyse", json=_holdings_payload())
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert client.calls["prices"] == 1


def test_analyse_score_matches_streamlit_scoring(client):
    """API and Streamlit app share one RiskLens Score function."""
    from risk.metrics import calculate_risklens_score

    body = client.post("/analyse", json=_holdings_payload()).json()
    expected, _ = calculate_risklens_score(
        volatility=body["volatility"],
        var=body["historical_var"],
        beta=body["beta"],
        max_drawdown=body["max_drawdown"],
        diversification_score=body["diversification_score"],
    )
    assert body["risklens_score"] == expected


# ---------------------------------------------------------------------------
# /upload-csv
# ---------------------------------------------------------------------------

def test_upload_csv_maps_groww_names_to_nse_symbols(client, monkeypatch):
    seen = {}
    original = data_service.get_price_data

    def spy(*args, **kwargs):
        seen["tickers"] = kwargs["tickers"]
        return original(*args, **kwargs)

    monkeypatch.setattr(data_service, "get_price_data", spy)
    csv = (
        "Symbol,Type,Quantity,Price,Date\n"
        "RELIANCE,BUY,10,2400,2023-01-10\n"
        "TCS,BUY,5,3300,2023-03-01\n"
    )
    resp = client.post("/upload-csv", files={"file": ("orders.csv", csv, "text/csv")})
    assert resp.status_code == 200, resp.text
    assert sorted(seen["tickers"]) == TICKERS


def test_upload_csv_without_open_positions_is_400(client):
    csv = "Symbol,Type,Quantity,Price,Date\nTCS,BUY,5,3300,2023-03-01\nTCS,SELL,5,3500,2023-06-01\n"
    resp = client.post("/upload-csv", files={"file": ("orders.csv", csv, "text/csv")})
    assert resp.status_code == 400


def test_upload_csv_with_missing_columns_is_400(client):
    resp = client.post("/upload-csv", files={"file": ("bad.csv", "foo,bar\n1,2\n", "text/csv")})
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# /live-price
# ---------------------------------------------------------------------------

def test_live_price_found(client, monkeypatch):
    monkeypatch.setattr(data_service, "get_live_price", lambda t, redis_client=None: (2890.0, "live"))
    resp = client.get("/live-price/reliance.ns")
    assert resp.status_code == 200
    assert resp.json() == {"ticker": "RELIANCE.NS", "price": 2890.0, "data_source": "live"}


def test_live_price_missing_is_404(client, monkeypatch):
    monkeypatch.setattr(data_service, "get_live_price", lambda t, redis_client=None: (None, "close"))
    assert client.get("/live-price/NOPE").status_code == 404


# ---------------------------------------------------------------------------
# /v1/portfolio/alpha
# ---------------------------------------------------------------------------

def _alpha_payload(weights):
    return {
        "tickers": TICKERS,
        "weights": weights,
        "start_date": "2022-01-01",
        "end_date": "2025-01-01",
    }


def test_alpha_uses_the_weights_sent(client):
    """Previously the route averaged stocks equally and ignored weights."""
    all_reliance = client.post("/v1/portfolio/alpha", json=_alpha_payload([1.0, 0.0])).json()
    all_tcs = client.post("/v1/portfolio/alpha", json=_alpha_payload([0.0, 1.0])).json()
    assert all_reliance["alpha"]["beta"] != pytest.approx(all_tcs["alpha"]["beta"])

    returns = calculate_returns(_synthetic_prices(TICKERS))
    expected = calculate_alpha(returns["RELIANCE.NS"].dropna(), returns["^NSEI"], 0.065)
    assert all_reliance["alpha"]["beta"] == pytest.approx(expected["beta"])
    assert all_reliance["alpha"]["alpha"] == pytest.approx(expected["alpha"])


def test_alpha_normalises_weights(client):
    a = client.post("/v1/portfolio/alpha", json=_alpha_payload([0.25, 0.75])).json()
    b = client.post("/v1/portfolio/alpha", json=_alpha_payload([1, 3])).json()
    assert a["alpha"]["alpha"] == pytest.approx(b["alpha"]["alpha"])


@pytest.mark.parametrize("weights", [[0.5], [0.5, -0.5], [0, 0]])
def test_alpha_rejects_bad_weights(client, weights):
    assert client.post("/v1/portfolio/alpha", json=_alpha_payload(weights)).status_code == 400


def test_alpha_rejects_empty_tickers(client):
    payload = _alpha_payload([])
    payload["tickers"] = []
    assert client.post("/v1/portfolio/alpha", json=payload).status_code == 400


# ---------------------------------------------------------------------------
# /v1/portfolio/sentiment
# ---------------------------------------------------------------------------

def test_sentiment_endpoint(client, monkeypatch):
    import data.sentiment as sentiment

    monkeypatch.setattr(
        sentiment,
        "analyse_portfolio_sentiment",
        lambda tickers: {"per_stock": {t: {"overall_label": "neutral"} for t in tickers}},
    )
    resp = client.post("/v1/portfolio/sentiment", json={"tickers": ["INFY.NS"]})
    assert resp.status_code == 200
    assert resp.json()["per_stock"]["INFY.NS"]["overall_label"] == "neutral"


# ---------------------------------------------------------------------------
# Redis helpers
# ---------------------------------------------------------------------------

def test_cache_helpers_round_trip():
    fake = FakeRedis()
    cache.set_json(fake, "k", {"a": 1}, ttl_seconds=60)
    assert cache.get_json(fake, "k") == {"a": 1}


def test_cache_helpers_tolerate_no_client_and_bad_json():
    assert cache.get_json(None, "k") is None
    cache.set_json(None, "k", {"a": 1}, ttl_seconds=60)  # no error
    fake = FakeRedis()
    fake.store["bad"] = "{not json"
    assert cache.get_json(fake, "bad") is None


def test_get_redis_client_returns_none_when_unreachable(monkeypatch):
    monkeypatch.setattr(cache, "REDIS_URL", "redis://127.0.0.1:1")
    assert cache.get_redis_client() is None
