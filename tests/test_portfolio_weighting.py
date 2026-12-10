"""
Regression tests for portfolio weighting and beta consistency.

These cover bugs that were fixed:
- calculate_var ignored portfolio weights and always used an equal-weight portfolio
- calculate_monte_carlo_var silently returned NaN when weights were a plain list/array
- multi-day Monte Carlo VaR compounded one day's return instead of simulating the horizon
- calculate_alpha mixed sample covariance (ddof=1) with population variance (ddof=0) in beta
"""

import numpy as np
import pandas as pd
import pytest

from risk.metrics import (
    calculate_alpha,
    calculate_monte_carlo_var,
    calculate_var,
)


@pytest.fixture
def two_stock_returns():
    """One calm stock and one wild stock, plus the benchmark."""
    rng = np.random.default_rng(7)
    idx = pd.date_range("2023-01-02", periods=750, freq="B")
    calm = rng.normal(0.0003, 0.005, len(idx))
    wild = rng.normal(0.0003, 0.03, len(idx))
    market = 0.5 * calm + 0.5 * wild + rng.normal(0, 0.002, len(idx))
    return pd.DataFrame({"CALM.NS": calm, "WILD.NS": wild, "^NSEI": market}, index=idx)


# ---------------------------------------------------------------------------
# Historical VaR
# ---------------------------------------------------------------------------

def test_var_uses_weights(two_stock_returns):
    """A portfolio that is 100% in the calm stock should have the calm stock's VaR."""
    var_calm_only = calculate_var(two_stock_returns, weights={"CALM.NS": 1.0, "WILD.NS": 0.0})
    expected = -two_stock_returns["CALM.NS"].quantile(0.05)
    assert var_calm_only == pytest.approx(expected)


def test_var_weights_change_the_answer(two_stock_returns):
    """Tilting towards the wild stock must raise VaR compared with tilting towards the calm one."""
    mostly_calm = calculate_var(two_stock_returns, weights={"CALM.NS": 0.9, "WILD.NS": 0.1})
    mostly_wild = calculate_var(two_stock_returns, weights={"CALM.NS": 0.1, "WILD.NS": 0.9})
    assert mostly_wild > mostly_calm * 3


def test_var_without_weights_is_equal_weight(two_stock_returns):
    """No weights keeps the old behaviour: an equal-weight portfolio."""
    stocks = two_stock_returns[["CALM.NS", "WILD.NS"]]
    expected = -stocks.mean(axis=1).quantile(0.05)
    assert calculate_var(two_stock_returns) == pytest.approx(expected)


def test_var_accepts_positional_weights(two_stock_returns):
    """A plain list lines up with the stock columns in order."""
    by_name = calculate_var(two_stock_returns, weights={"CALM.NS": 0.7, "WILD.NS": 0.3})
    by_position = calculate_var(two_stock_returns, weights=[0.7, 0.3])
    assert by_position == pytest.approx(by_name)


def test_var_rejects_wrong_number_of_weights(two_stock_returns):
    with pytest.raises(ValueError):
        calculate_var(two_stock_returns, weights=[0.5, 0.3, 0.2])


def test_var_normalises_weights(two_stock_returns):
    """Weights that don't sum to 1 (e.g. rupee amounts) are scaled, not used raw."""
    as_fractions = calculate_var(two_stock_returns, weights={"CALM.NS": 0.25, "WILD.NS": 0.75})
    as_rupees = calculate_var(two_stock_returns, weights={"CALM.NS": 25000, "WILD.NS": 75000})
    assert as_rupees == pytest.approx(as_fractions)


# ---------------------------------------------------------------------------
# Monte Carlo VaR
# ---------------------------------------------------------------------------

def test_monte_carlo_var_accepts_array_weights(two_stock_returns):
    """Previously a numpy array of weights produced NaN because nothing matched by name."""
    np.random.seed(0)
    result = calculate_monte_carlo_var(two_stock_returns, np.array([0.5, 0.5]))
    assert not np.isnan(result["var_pct"])
    assert result["var_pct"] > 0


def test_monte_carlo_var_matches_named_weights(two_stock_returns):
    np.random.seed(1)
    by_name = calculate_monte_carlo_var(two_stock_returns, pd.Series({"CALM.NS": 0.8, "WILD.NS": 0.2}))
    np.random.seed(1)
    by_position = calculate_monte_carlo_var(two_stock_returns, [0.8, 0.2])
    assert by_position["var_pct"] == pytest.approx(by_name["var_pct"])


def test_monte_carlo_var_close_to_historical(two_stock_returns):
    """Returns here are normal, so the simulated and historical VaR should roughly agree."""
    weights = {"CALM.NS": 0.5, "WILD.NS": 0.5}
    np.random.seed(2)
    mc = calculate_monte_carlo_var(two_stock_returns, weights, simulations=20000)["var_pct"]
    hist = calculate_var(two_stock_returns, weights=weights)
    assert mc == pytest.approx(hist, rel=0.15)


def test_monte_carlo_var_scales_with_square_root_of_time(two_stock_returns):
    """With a near-zero mean, 10-day VaR should be about sqrt(10) times 1-day VaR."""
    weights = {"CALM.NS": 0.5, "WILD.NS": 0.5}
    np.random.seed(3)
    one_day = calculate_monte_carlo_var(two_stock_returns, weights, simulations=40000, horizon=1)["var_pct"]
    np.random.seed(3)
    ten_day = calculate_monte_carlo_var(two_stock_returns, weights, simulations=40000, horizon=10)["var_pct"]
    assert ten_day / one_day == pytest.approx(np.sqrt(10), rel=0.1)


# ---------------------------------------------------------------------------
# Beta inside Jensen's alpha
# ---------------------------------------------------------------------------

def test_alpha_beta_matches_pandas(two_stock_returns):
    """Beta should equal sample cov / sample var, the same way the rest of the app computes it."""
    portfolio = two_stock_returns[["CALM.NS", "WILD.NS"]].mean(axis=1)
    market = two_stock_returns["^NSEI"]
    result = calculate_alpha(portfolio, market, risk_free_rate=0.065)
    expected_beta = portfolio.cov(market) / market.var()
    assert result["beta"] == pytest.approx(expected_beta, rel=1e-12)


def test_alpha_beta_of_market_against_itself_is_exactly_one(two_stock_returns):
    """Mixing ddof=1 and ddof=0 used to give n/(n-1) here instead of 1."""
    market = two_stock_returns["^NSEI"]
    result = calculate_alpha(market, market, risk_free_rate=0.065)
    assert result["beta"] == pytest.approx(1.0, abs=1e-12)
    assert result["alpha"] == pytest.approx(0.0, abs=1e-12)
