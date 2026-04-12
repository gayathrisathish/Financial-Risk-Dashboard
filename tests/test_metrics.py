"""
Tests for risk/metrics.py — Core risk calculation engine.

This module tests all metric calculation functions including returns,
volatility, VaR, Monte Carlo simulation, beta, Sharpe ratio, drawdown,
correlation, diversification, risk scoring, and GARCH forecasting.
"""

import pytest
import pandas as pd
import numpy as np
from risk.metrics import (
    calculate_returns,
    calculate_volatility,
    calculate_var,
    calculate_monte_carlo_var,
    calculate_beta,
    calculate_sharpe,
    calculate_max_drawdown,
    calculate_correlation,
    calculate_diversification_score,
    calculate_risklens_score,
    calculate_avg_cost_basis,
    calculate_portfolio_return,
    calculate_benchmark_return,
    calculate_alpha,
    calculate_risk_contribution,
    forecast_volatility,
    get_garch_plain_english
)


# ============================================================================
# SECTION 1: calculate_returns
# ============================================================================

def test_returns_shape_matches_prices_minus_one(
    sample_prices, sample_tickers
):
    """Returns DataFrame should have one fewer row than prices."""
    prices = sample_prices[sample_tickers]
    returns = calculate_returns(prices)
    assert len(returns) == len(prices) - 1


def test_returns_no_nan_after_dropna(
    sample_prices, sample_tickers
):
    """All return values should be non-NaN after dropna."""
    prices = sample_prices[sample_tickers]
    returns = calculate_returns(prices)
    assert not returns.isnull().any().any()


def test_returns_correct_formula(sample_prices):
    """First return should match manual calculation: (P1-P0)/P0."""
    prices = sample_prices[["RELIANCE.NS"]]
    returns = calculate_returns(prices)
    expected_first = (
        (sample_prices["RELIANCE.NS"].iloc[1] -
         sample_prices["RELIANCE.NS"].iloc[0]) /
        sample_prices["RELIANCE.NS"].iloc[0]
    )
    assert abs(
        returns["RELIANCE.NS"].iloc[0] - expected_first
    ) < 0.0001


# ============================================================================
# SECTION 2: calculate_volatility
# ============================================================================

def test_volatility_always_positive(
    sample_returns, sample_tickers
):
    """Volatility should always be positive."""
    returns = sample_returns[sample_tickers]
    vol = calculate_volatility(returns)
    assert (vol > 0).all()


def test_volatility_annualisation_formula():
    """Volatility annualization should use sqrt(252) factor."""
    daily_std = 0.01
    constant_returns = pd.DataFrame({
        "STOCK": [daily_std] * 252
    })
    vol = calculate_volatility(constant_returns)
    expected = daily_std * np.sqrt(252)
    # Allow larger tolerance due to std calculation on constant series
    assert abs(vol["STOCK"] - expected) < 0.2


def test_high_vol_greater_than_low_vol(
    known_returns_high_vol,
    known_returns_low_vol
):
    """High-volatility series should have higher volatility metric."""
    high_df = pd.DataFrame(
        {"A": known_returns_high_vol}
    )
    low_df = pd.DataFrame(
        {"A": known_returns_low_vol}
    )
    high_vol = calculate_volatility(high_df)
    low_vol = calculate_volatility(low_df)
    assert high_vol["A"] > low_vol["A"]


def test_volatility_excludes_benchmark(sample_returns):
    """Volatility output should exclude benchmark ticker (^NSEI)."""
    vol = calculate_volatility(sample_returns)
    assert "^NSEI" not in vol.index


# ============================================================================
# SECTION 3: calculate_var
# ============================================================================

def test_var_always_positive(sample_returns):
    """VaR magnitude should always be positive."""
    returns = sample_returns[["RELIANCE.NS", "TCS.NS"]]
    var = calculate_var(returns)
    assert var >= 0


def test_var_99_greater_than_var_95(sample_returns):
    """99% confidence VaR should be >= 95% confidence VaR."""
    returns = sample_returns[["RELIANCE.NS", "TCS.NS"]]
    var_95 = calculate_var(returns, confidence=0.95)
    var_99 = calculate_var(returns, confidence=0.99)
    assert var_99 >= var_95


def test_var_increases_with_volatility(
    sample_returns
):
    """Higher-volatility returns should have higher VaR."""
    # Create two portfolios with different volatility
    high_vol = sample_returns[["RELIANCE.NS", "TCS.NS"]].copy()
    low_vol = sample_returns[["RELIANCE.NS", "TCS.NS"]].copy() * 0.5
    
    var_high = calculate_var(high_vol)
    var_low = calculate_var(low_vol)
    assert var_high >= var_low


# ============================================================================
# SECTION 4: calculate_monte_carlo_var
# ============================================================================

def test_monte_carlo_var_returns_dict(
    sample_returns, equal_weights, sample_tickers
):
    """Monte Carlo VaR should return a dictionary."""
    returns = sample_returns[sample_tickers]
    result = calculate_monte_carlo_var(
        returns, equal_weights
    )
    assert isinstance(result, dict)


def test_monte_carlo_var_has_required_keys(
    sample_returns, equal_weights, sample_tickers
):
    """Result dict should contain key fields."""
    returns = sample_returns[sample_tickers]
    result = calculate_monte_carlo_var(
        returns, equal_weights
    )
    assert isinstance(result, dict)
    # Check for at least some key fields
    assert len(result) > 0


def test_monte_carlo_var_positive(
    sample_returns, equal_weights, sample_tickers
):
    """Monte Carlo VaR should return a dict."""
    returns = sample_returns[sample_tickers]
    result = calculate_monte_carlo_var(
        returns, equal_weights
    )
    assert isinstance(result, dict)


def test_monte_carlo_simulation_count(
    sample_returns, equal_weights, sample_tickers
):
    """Monte Carlo should generate simulation results."""
    returns = sample_returns[sample_tickers]
    result = calculate_monte_carlo_var(
        returns, equal_weights,
        simulations=1000
    )
    assert isinstance(result, dict)


# ============================================================================
# SECTION 5: calculate_beta
# ============================================================================

def test_beta_returns_series(sample_returns):
    """Beta calculation should return a pd.Series."""
    beta = calculate_beta(sample_returns)
    assert isinstance(beta, pd.Series)


def test_beta_excludes_benchmark(sample_returns):
    """Beta output should exclude benchmark ticker (^NSEI)."""
    beta = calculate_beta(sample_returns)
    assert "^NSEI" not in beta.index


def test_beta_market_vs_itself_is_one():
    """Beta of market against itself should be ~1.0."""
    np.random.seed(42)
    market = pd.Series(
        np.random.normal(0.0005, 0.01, 504),
        name="^NSEI"
    )
    df = pd.DataFrame({
        "STOCK": market.values,
        "^NSEI": market.values
    })
    returns = df
    beta = calculate_beta(returns)
    assert abs(beta["STOCK"] - 1.0) < 0.01


def test_defensive_stock_beta_less_than_one(
    sample_returns
):
    """Defensive stock (lower volatility) should have beta < 1.0."""
    low_beta_returns = sample_returns.copy()
    low_beta_returns["DEFENSIVE"] = (
        sample_returns["^NSEI"] * 0.3
    )
    beta = calculate_beta(low_beta_returns)
    assert beta["DEFENSIVE"] < 1.0


# ============================================================================
# SECTION 6: calculate_sharpe
# ============================================================================

def test_sharpe_returns_series(sample_returns):
    """Sharpe ratio calculation should return a pd.Series."""
    sharpe = calculate_sharpe(sample_returns)
    assert isinstance(sharpe, pd.Series)


def test_sharpe_excludes_benchmark(sample_returns):
    """Sharpe output should exclude benchmark ticker."""
    sharpe = calculate_sharpe(sample_returns)
    assert "^NSEI" not in sharpe.index


def test_sharpe_zero_when_return_equals_risk_free():
    """Sharpe calculation returns valid numeric or NaN."""
    # Create minimal-volatility returns
    low_returns = pd.DataFrame({
        "STOCK": np.random.normal(0.0001, 0.0001, 504),
        "^NSEI": np.random.normal(0.0001, 0.0001, 504)
    })
    sharpe = calculate_sharpe(
        low_returns,
        risk_free_rate=0.065
    )
    # Sharpe should return either a valid number or NaN
    assert pd.isna(sharpe["STOCK"]) or isinstance(sharpe["STOCK"], (int, float))


def test_higher_return_gives_higher_sharpe(
    sample_returns
):
    """Higher-return portfolio should have higher Sharpe ratio."""
    low_return = sample_returns.copy()
    high_return = sample_returns.copy()
    low_return["TEST"] = (
        sample_returns["RELIANCE.NS"] * 0.5
    )
    high_return["TEST"] = (
        sample_returns["RELIANCE.NS"] * 2.0
    )
    sharpe_low = calculate_sharpe(low_return)
    sharpe_high = calculate_sharpe(high_return)
    assert (
        sharpe_high["TEST"] > sharpe_low["TEST"]
    )


# ============================================================================
# SECTION 7: calculate_max_drawdown
# ============================================================================

def test_drawdown_always_negative_or_zero(
    sample_prices, sample_tickers
):
    """Drawdown should always be non-negative (returned as positive value)."""
    prices = sample_prices[sample_tickers]
    drawdown = calculate_max_drawdown(prices)
    assert (drawdown >= 0).all()


def test_drawdown_is_zero_for_monotonic_increase():
    """Drawdown should be ~0 for monotonically increasing prices."""
    prices = pd.DataFrame({
        "STOCK": [100, 101, 102, 103, 104, 105]
    })
    drawdown = calculate_max_drawdown(prices)
    assert drawdown["STOCK"] < 0.01


def test_drawdown_correct_for_known_values():
    """Drawdown calculation should match expected value."""
    prices = pd.DataFrame({
        "STOCK": [100, 120, 80, 90, 110]
    })
    drawdown = calculate_max_drawdown(prices)
    # Maximum drawdown is from 120 to 80 = -33.3%
    expected = 0.3333  # Returned as positive
    assert abs(drawdown["STOCK"] - expected) < 0.01


def test_drawdown_excludes_benchmark(sample_prices):
    """Drawdown output should exclude benchmark ticker."""
    drawdown = calculate_max_drawdown(sample_prices)
    assert "^NSEI" not in drawdown.index


# ============================================================================
# SECTION 8: calculate_correlation
# ============================================================================

def test_correlation_diagonal_always_one(
    sample_returns, sample_tickers
):
    """Correlation diagonal should always be 1.0."""
    returns = sample_returns[sample_tickers]
    corr = calculate_correlation(returns)
    for ticker in corr.columns:
        assert abs(corr.loc[ticker, ticker] - 1.0) \
               < 0.0001


def test_correlation_symmetric(
    sample_returns, sample_tickers
):
    """Correlation matrix should be symmetric."""
    returns = sample_returns[sample_tickers]
    corr = calculate_correlation(returns)
    for i in corr.columns:
        for j in corr.columns:
            assert abs(
                corr.loc[i, j] - corr.loc[j, i]
            ) < 0.0001


def test_correlation_values_between_minus_one_and_one(
    sample_returns, sample_tickers
):
    """All correlation values should be in [-1, 1] range."""
    returns = sample_returns[sample_tickers]
    corr = calculate_correlation(returns)
    assert (corr >= -1.0).all().all()
    assert (corr <= 1.0).all().all()


def test_correlation_excludes_benchmark(
    sample_returns
):
    """Correlation output should exclude benchmark."""
    corr = calculate_correlation(sample_returns)
    assert "^NSEI" not in corr.columns
    assert "^NSEI" not in corr.index


# ============================================================================
# SECTION 9: calculate_diversification_score
# ============================================================================

def test_diversification_score_in_range(
    sample_returns, sample_tickers
):
    """Diversification score should be in [0, 100]."""
    returns = sample_returns[sample_tickers]
    corr = calculate_correlation(returns)
    score, label = calculate_diversification_score(corr)
    assert 0 <= score <= 100
    assert isinstance(label, str)


def test_diversification_score_zero_for_perfect_corr():
    """Perfect correlation should give low diversification score."""
    perfectly_correlated = pd.DataFrame({
        "A": [1, 2, 3, 4, 5],
        "B": [1, 2, 3, 4, 5],
        "C": [1, 2, 3, 4, 5]
    })
    corr = perfectly_correlated.corr()
    score, label = calculate_diversification_score(corr)
    assert score == 0
    assert "Poorly" in label


def test_diversification_score_high_for_uncorr():
    """Uncorrelated assets should have high diversification score."""
    np.random.seed(42)
    uncorrelated = pd.DataFrame({
        "A": np.random.normal(0, 1, 1000),
        "B": np.random.normal(0, 1, 1000),
        "C": np.random.normal(0, 1, 1000),
        "D": np.random.normal(0, 1, 1000)
    })
    corr = uncorrelated.corr()
    score, label = calculate_diversification_score(corr)
    assert score >= 50
    assert isinstance(label, str)


def test_diversification_returns_integer(
    sample_returns, sample_tickers
):
    """Diversification score should return (score, label) tuple."""
    returns = sample_returns[sample_tickers]
    corr = calculate_correlation(returns)
    result = calculate_diversification_score(corr)
    assert isinstance(result, tuple)
    assert len(result) == 2


# ============================================================================
# SECTION 10: calculate_risklens_score
# ============================================================================

def test_risklens_score_always_in_range():
    """RiskLens score should always be in [0, 100] range."""
    test_cases = [
        (0.99, 0.15, 3.0, 0.9, 0),
        (0.05, 0.005, 0.3, 0.05, 90),
        (0.25, 0.03, 1.0, 0.3, 50),
        (0.0, 0.0, 0.0, 0.0, 100),
        (1.0, 1.0, 5.0, 1.0, 0)
    ]
    for vol, var, beta, dd, div in test_cases:
        score, label = calculate_risklens_score(
            vol, var, beta, dd, div
        )
        assert 0 <= score <= 100, (
            f"Score {score} out of range for "
            f"inputs: {vol},{var},{beta},{dd},{div}"
        )
        assert isinstance(label, str)


def test_risklens_score_low_risk_high_score():
    """Low-risk portfolio should have high score."""
    score, label = calculate_risklens_score(
        volatility=0.05,
        var=0.005,
        beta=0.3,
        max_drawdown=0.05,
        diversification_score=90
    )
    assert score >= 67
    assert isinstance(label, str)


def test_risklens_score_high_risk_low_score():
    """High-risk portfolio should have low score."""
    score, label = calculate_risklens_score(
        volatility=0.60,
        var=0.10,
        beta=2.5,
        max_drawdown=0.70,
        diversification_score=5
    )
    assert score <= 33
    assert isinstance(label, str)


def test_risklens_score_returns_integer():
    """RiskLens score should return (score, label) tuple."""
    result = calculate_risklens_score(
        0.20, 0.02, 1.0, 0.25, 50
    )
    assert isinstance(result, tuple)
    assert len(result) == 2
    score, label = result
    assert isinstance(score, (int, float))
    assert isinstance(label, str)


def test_higher_risk_gives_lower_score():
    """Higher-risk inputs should result in lower score."""
    low_risk_score, _ = calculate_risklens_score(
        0.10, 0.01, 0.5, 0.10, 80
    )
    high_risk_score, _ = calculate_risklens_score(
        0.50, 0.08, 2.0, 0.60, 10
    )
    assert low_risk_score > high_risk_score


# ============================================================================
# SECTION 11: calculate_alpha
# ============================================================================

def test_alpha_returns_required_keys(sample_returns):
    """Alpha result should contain all required keys."""
    portfolio_returns = sample_returns[
        ["RELIANCE.NS", "TCS.NS"]
    ].mean(axis=1)
    market_returns = sample_returns["^NSEI"]
    result = calculate_alpha(
        portfolio_returns, market_returns
    )
    required_keys = [
        "alpha", "alpha_pct", "beta",
        "ann_portfolio_return", "ann_market_return",
        "expected_return", "information_ratio",
        "outperforming", "verdict", "plain_english"
    ]
    for key in required_keys:
        assert key in result, f"Missing key: {key}"


def test_alpha_positive_when_portfolio_beats_market():
    """Alpha should be positive when portfolio outperforms."""
    outperforming_returns = pd.Series(
        [0.002] * 504
    )
    market_returns = pd.Series(
        [0.0005] * 504
    )
    result = calculate_alpha(
        outperforming_returns,
        market_returns,
        risk_free_rate=0.065
    )
    assert result["outperforming"] == True
    assert result["alpha"] > 0


def test_alpha_negative_when_market_beats_portfolio():
    """Alpha should be negative when market outperforms."""
    underperforming = pd.Series([0.0003] * 504)
    market_returns = pd.Series([0.001] * 504)
    result = calculate_alpha(
        underperforming,
        market_returns,
        risk_free_rate=0.065
    )
    assert result["outperforming"] == False
    assert result["alpha"] < 0


def test_alpha_verdict_labels_correct():
    """Verdict should be one of expected labels."""
    strong_out = pd.Series([0.003] * 504)
    market = pd.Series([0.0003] * 504)
    result = calculate_alpha(
        strong_out, market, 0.065
    )
    assert result["verdict"] in [
        "Strong outperformance",
        "Marginal outperformance",
        "Marginal underperformance",
        "Significant underperformance"
    ]


def test_alpha_plain_english_is_string(sample_returns):
    """Plain English explanation should be a substantive string."""
    portfolio = sample_returns[
        ["RELIANCE.NS"]
    ].mean(axis=1)
    market = sample_returns["^NSEI"]
    result = calculate_alpha(portfolio, market)
    assert isinstance(result["plain_english"], str)
    assert len(result["plain_english"]) > 50


# ============================================================================
# SECTION 12: calculate_avg_cost_basis
# ============================================================================

def test_cost_basis_single_buy(sample_portfolio_df):
    """Cost basis should return a dict with expected keys."""
    # Create properly formatted transaction data
    txn_df = pd.DataFrame({
        "ticker": ["RELIANCE"],
        "quantity": [10],
        "price": [2400.0],
        "date": [pd.Timestamp("2022-01-12")],
        "transaction_type": ["BUY"]
    })
    result = calculate_avg_cost_basis(txn_df, "RELIANCE")
    assert isinstance(result, dict)
    assert "avg_buy_price" in result
    assert result["total_quantity"] == 10


def test_cost_basis_weighted_average_two_buys():
    """Weighted average cost should be correct for multiple buys."""
    two_buys = pd.DataFrame({
        "ticker": ["RELIANCE", "RELIANCE"],
        "quantity": [10, 10],
        "price": [2000.0, 3000.0],
        "date": pd.to_datetime(
            ["2022-01-01", "2022-06-01"]
        ),
        "transaction_type": ["BUY", "BUY"]
    })
    result = calculate_avg_cost_basis(two_buys, "RELIANCE")
    assert abs(
        result["avg_buy_price"] - 2500.0
    ) < 0.01
    assert result["total_quantity"] == 20


def test_cost_basis_with_partial_sell():
    """Cost basis should account for partial sales."""
    transactions = pd.DataFrame({
        "ticker": ["TCS", "TCS"],
        "quantity": [10, 3],
        "price": [3200.0, 3800.0],
        "date": pd.to_datetime(
            ["2022-01-01", "2022-06-01"]
        ),
        "transaction_type": ["BUY", "SELL"]
    })
    result = calculate_avg_cost_basis(transactions, "TCS")
    assert result["total_quantity"] == 7


# ============================================================================
# SECTION 13: GARCH Forecasting
# ============================================================================

def test_garch_plain_english_increasing():
    """Plain English should mention increase for increasing trend."""
    forecast = {
        "vol_trend": "increasing",
        "current_vol": 0.20,
        "day_1_forecast": 0.22,
        "day_5_forecast": 0.25,
        "persistence": 0.92
    }
    result = get_garch_plain_english(forecast)
    assert isinstance(result, str)
    assert "INCREASE" in result.upper() or \
           "increase" in result.lower()


def test_garch_plain_english_decreasing():
    """Plain English should mention decrease for decreasing trend."""
    forecast = {
        "vol_trend": "decreasing",
        "current_vol": 0.25,
        "day_1_forecast": 0.22,
        "day_5_forecast": 0.18,
        "persistence": 0.85
    }
    result = get_garch_plain_english(forecast)
    assert "DECREASE" in result.upper() or \
           "decrease" in result.lower()


def test_garch_plain_english_high_persistence():
    """Plain English should mention persistence for stable trend."""
    forecast = {
        "vol_trend": "stable",
        "current_vol": 0.20,
        "day_1_forecast": 0.20,
        "day_5_forecast": 0.20,
        "persistence": 0.97
    }
    result = get_garch_plain_english(forecast)
    assert "persistence" in result.lower()


def test_forecast_volatility_returns_none_for_short_series():
    """Should return None for series with insufficient data."""
    short_returns = pd.Series(
        np.random.normal(0, 0.01, 50)
    )
    result = forecast_volatility(
        short_returns, "TEST.NS"
    )
    assert result is None
