"""
Tests for transaction accounting, the equity curve, drawdown, sector exposure,
and the optimiser / efficient frontier.
"""

import numpy as np
import pandas as pd
import pytest

from risk.metrics import (
    calculate_avg_cost_basis,
    calculate_efficient_frontier,
    calculate_portfolio_equity_curve,
    calculate_portfolio_summary,
    calculate_returns_drawdown,
    calculate_risk_contribution,
    calculate_sector_exposure,
    compare_current_vs_optimised,
    get_optimised_weights,
)


def _tx(rows):
    return pd.DataFrame(rows, columns=["ticker", "transaction_type", "quantity", "price", "date"]).assign(
        date=lambda d: pd.to_datetime(d["date"])
    )


# ---------------------------------------------------------------------------
# FIFO cost basis and portfolio summary
# ---------------------------------------------------------------------------

def test_fifo_cost_basis_and_realised_pnl():
    tx = _tx([
        ("INFY.NS", "BUY", 10, 100.0, "2024-01-02"),
        ("INFY.NS", "BUY", 10, 120.0, "2024-02-01"),
        ("INFY.NS", "SELL", 15, 130.0, "2024-03-01"),
    ])
    basis = calculate_avg_cost_basis(tx, "INFY.NS")
    # First 10 sold at +30 each, next 5 at +10 each
    assert basis["realised_pnl"] == pytest.approx(350.0)
    assert basis["total_quantity"] == pytest.approx(5)
    assert basis["avg_buy_price"] == pytest.approx(120.0)
    assert basis["total_invested"] == pytest.approx(600.0)


def test_cost_basis_unknown_ticker_and_empty_frame():
    tx = _tx([("INFY.NS", "BUY", 10, 100.0, "2024-01-02")])
    assert calculate_avg_cost_basis(tx, "TCS.NS")["total_quantity"] == 0
    assert calculate_avg_cost_basis(tx.iloc[0:0], "INFY.NS")["total_quantity"] == 0


def test_portfolio_summary_totals():
    tx = _tx([
        ("INFY.NS", "BUY", 10, 100.0, "2024-01-02"),
        ("TCS.NS", "BUY", 2, 3000.0, "2024-01-02"),
        ("TCS.NS", "SELL", 1, 3500.0, "2024-02-02"),
    ])
    summary, totals = calculate_portfolio_summary(tx, {"INFY.NS": 110.0, "TCS.NS": 3200.0})
    assert set(summary["ticker"]) == {"INFY.NS", "TCS.NS"}
    assert totals["total_invested"] == pytest.approx(1000 + 3000)
    assert totals["total_current_value"] == pytest.approx(1100 + 3200)
    assert totals["total_unrealised_pnl"] == pytest.approx(100 + 200)
    assert totals["total_realised_pnl"] == pytest.approx(500)


def test_portfolio_summary_missing_price_is_nan():
    tx = _tx([("INFY.NS", "BUY", 10, 100.0, "2024-01-02")])
    summary, totals = calculate_portfolio_summary(tx, {})
    assert np.isnan(summary.loc[0, "current_value"])
    assert totals["total_current_value"] == 0.0


def test_portfolio_summary_empty():
    summary, totals = calculate_portfolio_summary(_tx([]), {})
    assert summary.empty
    assert totals["total_invested"] == 0.0


# ---------------------------------------------------------------------------
# Equity curve
# ---------------------------------------------------------------------------

@pytest.fixture
def weekday_prices():
    idx = pd.bdate_range("2024-01-01", "2024-01-12")
    return pd.DataFrame({"INFY.NS": 100.0, "^NSEI": 20000.0}, index=idx)


def test_equity_curve_follows_buys_and_sells(weekday_prices):
    tx = _tx([
        ("INFY.NS", "BUY", 10, 100.0, "2024-01-02"),
        ("INFY.NS", "SELL", 4, 100.0, "2024-01-09"),
    ])
    curve = calculate_portfolio_equity_curve(tx, weekday_prices)
    assert curve.loc["2024-01-01"] == 0.0
    assert curve.loc["2024-01-02"] == 1000.0
    assert curve.loc["2024-01-09"] == 600.0


def test_equity_curve_counts_weekend_trades(weekday_prices):
    """A trade dated on a Saturday used to be skipped because no price row matched it."""
    tx = _tx([("INFY.NS", "BUY", 10, 100.0, "2024-01-06")])  # Saturday
    curve = calculate_portfolio_equity_curve(tx, weekday_prices)
    assert curve.loc["2024-01-05"] == 0.0
    assert curve.loc["2024-01-08"] == 1000.0  # Monday
    assert curve.iloc[-1] == 1000.0


def test_equity_curve_empty_inputs(weekday_prices):
    assert calculate_portfolio_equity_curve(_tx([]), weekday_prices).empty
    tx = _tx([("INFY.NS", "BUY", 10, 100.0, "2024-01-02")])
    assert calculate_portfolio_equity_curve(tx, pd.DataFrame()).empty


# ---------------------------------------------------------------------------
# Drawdown from returns
# ---------------------------------------------------------------------------

def test_returns_drawdown_known_path():
    # Up 10%, down 50%, up 20%: peak 1.1, trough 0.55 -> 50% drawdown
    assert calculate_returns_drawdown(pd.Series([0.10, -0.50, 0.20])) == pytest.approx(0.5)


def test_returns_drawdown_zero_when_only_rising():
    assert calculate_returns_drawdown(pd.Series([0.01, 0.02, 0.0])) == 0.0


def test_selling_shares_is_not_a_drawdown(weekday_prices):
    """The value curve halves when you sell half, but the price never fell."""
    tx = _tx([
        ("INFY.NS", "BUY", 10, 100.0, "2024-01-02"),
        ("INFY.NS", "SELL", 5, 100.0, "2024-01-09"),
    ])
    curve = calculate_portfolio_equity_curve(tx, weekday_prices)
    value_based = 1 - curve.loc["2024-01-09":].min() / curve.max()
    assert value_based == pytest.approx(0.5)

    returns = weekday_prices["INFY.NS"].pct_change().dropna()
    assert calculate_returns_drawdown(returns) == 0.0


def test_returns_drawdown_empty():
    assert np.isnan(calculate_returns_drawdown(pd.Series(dtype=float)))


# ---------------------------------------------------------------------------
# Sector exposure
# ---------------------------------------------------------------------------

def test_sector_exposure_flags_concentration():
    holdings = pd.DataFrame({"ticker": ["A", "B", "C"], "current_value": [500.0, 300.0, 200.0]})
    sectors = pd.DataFrame({
        "ticker": ["A", "B", "C"],
        "sector": ["IT", "IT", "Banks"],
        "industry": ["Software", "Software", "Banking"],
    })
    df, warn, sector = calculate_sector_exposure(holdings, sectors)
    assert df["exposure_pct"].sum() == pytest.approx(100.0)
    assert warn is True and sector == "IT"
    assert df.loc[df["sector"] == "IT", "exposure_pct"].item() == pytest.approx(80.0)


def test_sector_exposure_without_metadata_is_unknown():
    holdings = pd.DataFrame({"ticker": ["A"], "invested_value": [100.0]})
    df, warn, _ = calculate_sector_exposure(holdings, None)
    assert df["sector"].tolist() == ["Unknown"]
    assert warn is True  # 100% in one bucket


# ---------------------------------------------------------------------------
# Optimiser, efficient frontier, risk contribution
# ---------------------------------------------------------------------------

@pytest.fixture
def three_stocks():
    rng = np.random.default_rng(21)
    idx = pd.bdate_range("2022-01-03", periods=750)
    return pd.DataFrame({
        "LOWVOL.NS": rng.normal(0.0004, 0.006, len(idx)),
        "MID.NS": rng.normal(0.0006, 0.012, len(idx)),
        "HIGHVOL.NS": rng.normal(0.0003, 0.025, len(idx)),
        "^NSEI": rng.normal(0.0004, 0.01, len(idx)),
    }, index=idx)


def _ann_stats(returns, weights, rf=0.065):
    r = returns.drop(columns="^NSEI")
    w = np.array([weights[c] for c in r.columns])
    ret = float(r.mean().to_numpy() @ w * 252)
    vol = float(np.sqrt(w @ r.cov().to_numpy() @ w) * np.sqrt(252))
    return ret, vol, (ret - rf) / vol


@pytest.mark.parametrize("objective", ["max_sharpe", "min_variance"])
def test_optimised_weights_are_valid(three_stocks, objective):
    w = get_optimised_weights(three_stocks, 0.065, objective=objective)
    assert set(w) == {"LOWVOL.NS", "MID.NS", "HIGHVOL.NS"}
    assert sum(w.values()) == pytest.approx(1.0)
    assert all(0.0 <= v <= 1.0 for v in w.values())


def test_max_sharpe_beats_equal_weight(three_stocks):
    equal = {c: 1 / 3 for c in ["LOWVOL.NS", "MID.NS", "HIGHVOL.NS"]}
    best = get_optimised_weights(three_stocks, 0.065, objective="max_sharpe")
    assert _ann_stats(three_stocks, best)[2] >= _ann_stats(three_stocks, equal)[2] - 1e-9


def test_min_variance_is_least_volatile(three_stocks):
    equal = {c: 1 / 3 for c in ["LOWVOL.NS", "MID.NS", "HIGHVOL.NS"]}
    minvar = get_optimised_weights(three_stocks, 0.065, objective="min_variance")
    assert _ann_stats(three_stocks, minvar)[1] <= _ann_stats(three_stocks, equal)[1]
    assert max(minvar, key=minvar.get) == "LOWVOL.NS"


def test_frontier_current_portfolio_uses_given_weights(three_stocks):
    np.random.seed(0)
    weights = pd.Series({"LOWVOL.NS": 0.6, "MID.NS": 0.3, "HIGHVOL.NS": 0.1})
    frontier, current, max_idx, min_idx = calculate_efficient_frontier(three_stocks, weights, 0.065, num_portfolios=500)
    ret, vol, sharpe = _ann_stats(three_stocks, weights.to_dict())
    assert current["annual_vol"] == pytest.approx(vol)
    assert current["sharpe_ratio"] == pytest.approx(sharpe)
    assert len(frontier) == 500
    assert frontier.loc[max_idx, "sharpe_ratio"] == frontier["sharpe_ratio"].max()
    assert frontier.loc[min_idx, "annual_vol"] == frontier["annual_vol"].min()

    np.random.seed(0)
    _, by_position, _, _ = calculate_efficient_frontier(three_stocks, [0.6, 0.3, 0.1], 0.065, num_portfolios=500)
    assert by_position["annual_vol"] == pytest.approx(vol)


def test_compare_current_vs_optimised(three_stocks):
    current = pd.Series({"LOWVOL.NS": 0.2, "MID.NS": 0.2, "HIGHVOL.NS": 0.6})
    optimised = get_optimised_weights(three_stocks, 0.065)
    result = compare_current_vs_optimised(three_stocks, current, optimised, 0.065)
    assert result["optimised"]["sharpe"] >= result["current"]["sharpe"]
    assert sum(c["change_pct"] for c in result["weight_changes"]) == pytest.approx(0.0, abs=1e-9)


def test_risk_contribution_sums_to_100(three_stocks):
    weights = pd.Series({"LOWVOL.NS": 1 / 3, "MID.NS": 1 / 3, "HIGHVOL.NS": 1 / 3})
    df = calculate_risk_contribution(three_stocks, weights)
    assert df["risk_contribution_pct"].sum() == pytest.approx(100.0)
    assert df.iloc[0]["ticker"] == "HIGHVOL.NS"


# ---------------------------------------------------------------------------
# Historical stress test (yfinance mocked)
# ---------------------------------------------------------------------------

def _crash_prices(symbol, start=None, end=None, **kwargs):
    idx = pd.bdate_range("2020-01-15", "2020-04-30")
    drops = {"SAFE.NS": 0.9, "RISKY.NS": 0.5, "^NSEI": 0.7}  # end price / start price
    path = np.linspace(100.0, 100.0 * drops.get(symbol, 1.0), len(idx))
    if symbol == "GONE.NS":
        return pd.DataFrame()
    return pd.DataFrame({"Close": path}, index=idx)


def test_stress_test_weighted_loss(monkeypatch):
    import risk.metrics as rm

    monkeypatch.setattr(rm.yf, "download", _crash_prices)
    result = rm.run_stress_test(
        ["SAFE.NS", "RISKY.NS"], [0.75, 0.25], "2020 COVID Crash", current_portfolio_value=200000
    )
    # 75% lost 10%, 25% lost 50% -> portfolio down 20%
    assert result["portfolio_return"] == pytest.approx(-0.20)
    assert result["benchmark_return"] == pytest.approx(-0.30)
    assert result["portfolio_loss_inr"] == pytest.approx(-40000)
    assert result["worst_stock"] == "RISKY.NS" and result["best_stock"] == "SAFE.NS"


def test_stress_test_skips_tickers_without_history(monkeypatch):
    import risk.metrics as rm

    monkeypatch.setattr(rm.yf, "download", _crash_prices)
    with pytest.warns(UserWarning):
        result = rm.run_stress_test(["GONE.NS", "SAFE.NS"], {"GONE.NS": 0.5, "SAFE.NS": 0.5}, "2020 COVID Crash")
    assert result["portfolio_return"] == pytest.approx(-0.10)


def test_stress_test_unknown_period():
    import risk.metrics as rm

    with pytest.raises(ValueError):
        rm.run_stress_test(["SAFE.NS"], [1.0], "Not a real crisis")


# ---------------------------------------------------------------------------
# Plain-English summaries
# ---------------------------------------------------------------------------

def test_plain_english_var_in_rupees():
    from risk.metrics import get_plain_english

    text = get_plain_english("var", 0.025, portfolio_value=100000)
    assert "₹2500.00" in text and "₹100000.00" in text


@pytest.mark.parametrize("metric", ["volatility", "beta", "sharpe", "drawdown", "correlation", "return", "other"])
def test_plain_english_covers_each_metric(metric):
    from risk.metrics import get_plain_english

    assert isinstance(get_plain_english(metric, 0.5), str)


@pytest.mark.parametrize("trend, word", [("increasing", "INCREASE"), ("decreasing", "DECREASE"), ("stable", "STABLE")])
def test_garch_plain_english(trend, word):
    from risk.metrics import get_garch_plain_english

    text = get_garch_plain_english({
        "vol_trend": trend, "current_vol": 0.2, "day_1_forecast": 0.18,
        "day_5_forecast": 0.22, "persistence": 0.97,
    })
    assert word in text
    assert "persistence" in text
    assert get_garch_plain_english(None).startswith("GARCH forecast unavailable")
