"""Time the Monte Carlo VaR and the /analyse endpoint on synthetic data.

Runs offline. From the repo root:

    python scripts/benchmark.py
"""

from __future__ import annotations

import os
import statistics
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "api"))

from risk.metrics import calculate_monte_carlo_var  # noqa: E402


def _returns(n_stocks: int, days: int = 756) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range(end="2025-01-01", periods=days)
    cols = {f"S{i}.NS": rng.normal(0.0004, 0.015, days) for i in range(n_stocks)}
    cols["^NSEI"] = rng.normal(0.0004, 0.01, days)
    return pd.DataFrame(cols, index=idx)


def _time(fn, repeats: int = 20) -> tuple[float, float]:
    fn()  # warm-up
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        runs.append((time.perf_counter() - t0) * 1000)
    return statistics.median(runs), max(runs)


def bench_monte_carlo() -> None:
    print("Monte Carlo VaR, 10,000 simulations, 3 years of daily returns")
    for n in (4, 10, 25):
        returns = _returns(n)
        weights = pd.Series(1.0 / n, index=[c for c in returns.columns if c != "^NSEI"])
        median, worst = _time(lambda: calculate_monte_carlo_var(returns, weights, simulations=10000))
        print(f"  {n:>2} stocks: median {median:6.1f} ms  (max {worst:6.1f} ms)")


def bench_api() -> None:
    from fastapi.testclient import TestClient

    import main
    from services import data as data_service

    prices = (1 + _returns(4)).cumprod() * 1000
    prices.columns = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "^NSEI"]
    data_service.get_price_data = lambda **kw: prices
    data_service.get_live_prices = lambda tickers, redis_client=None: ({t: 1000.0 for t in tickers}, "close")

    class FakeRedis:
        def __init__(self):
            self.store = {}

        def get(self, key):
            return self.store.get(key)

        def setex(self, key, ttl, value):
            self.store[key] = value

        def ping(self):
            return True

    client = TestClient(main.app)
    payload = {"holdings": [
        {"ticker": t, "quantity": 10, "buy_price": 1000, "buy_date": "2023-01-02"}
        for t in ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"]
    ]}

    main.app.state.redis_client = None
    median, worst = _time(lambda: client.post("/analyse", json=payload))
    print("POST /analyse, 4 holdings, market data mocked")
    print(f"  no cache:     median {median:6.1f} ms  (max {worst:6.1f} ms)")

    main.app.state.redis_client = FakeRedis()
    client.post("/analyse", json=payload)
    median, worst = _time(lambda: client.post("/analyse", json=payload))
    print(f"  cache hit:    median {median:6.1f} ms  (max {worst:6.1f} ms)")
    print("  (real requests also include the yfinance download, which depends on your network)")


if __name__ == "__main__":
    bench_monte_carlo()
    print()
    bench_api()
