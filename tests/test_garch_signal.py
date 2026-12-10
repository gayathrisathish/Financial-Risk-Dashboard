"""
Tests for the GARCH volatility signal used by the combined news + volatility alert.

The signal compares the GARCH forecast with recent (1-month) realised volatility
and with the long-run level. The old trigger only checked whether the 5-day
forecast path was rising, which mostly happens after a calm spell because GARCH
forecasts drift back up towards their long-run average.
"""

import numpy as np
import pandas as pd
import pytest

from risk.metrics import forecast_volatility, forecast_portfolio_volatility


def _garch_path(n, omega, alpha, beta, seed, shocks=None):
    """Simulate returns from a GARCH(1,1) process, optionally forcing some shocks."""
    rng = np.random.default_rng(seed)
    var = omega / (1 - alpha - beta)
    out = np.empty(n)
    for t in range(n):
        z = rng.standard_normal()
        if shocks and t in shocks:
            z = shocks[t]
        out[t] = np.sqrt(var) * z
        var = omega + alpha * out[t] ** 2 + beta * var
    return pd.Series(out)


@pytest.fixture
def base_params():
    # Daily variance ~ (1.5%)^2 long run, typical equity persistence.
    return dict(omega=0.000225 * 0.05, alpha=0.08, beta=0.87)


def test_forecast_returns_signal_fields(base_params):
    series = _garch_path(750, seed=1, **base_params)
    result = forecast_volatility(series, "TEST")
    assert result is not None
    for key in ("recent_realised_vol", "forecast_avg_vol", "vol_signal"):
        assert key in result
    assert result["vol_signal"] in {"elevated", "normal", "subdued"}


def test_fresh_shock_gives_elevated_signal(base_params):
    """Big moves in the last two days after a normal month should be flagged."""
    n = 750
    series = _garch_path(n, seed=2, shocks={n - 2: -5.0, n - 1: 4.5}, **base_params)
    result = forecast_volatility(series, "SHOCK")
    assert result["vol_signal"] == "elevated"
    assert result["forecast_avg_vol"] > result["recent_realised_vol"]


def test_calm_spell_is_not_flagged_even_if_forecast_path_rises(base_params):
    """After a very quiet month, GARCH forecasts rise back towards normal.

    That used to count as "increasing" volatility and could fire the alert.
    It should not count as elevated.
    """
    n = 750
    calm = {t: 0.05 for t in range(n - 30, n)}
    series = _garch_path(n, seed=3, shocks=calm, **base_params)
    result = forecast_volatility(series, "CALM")
    assert result["vol_trend"] == "increasing"
    assert result["vol_signal"] != "elevated"


def test_short_history_returns_none():
    assert forecast_volatility(pd.Series(np.random.normal(0, 0.01, 50)), "SHORT") is None


def test_portfolio_forecast_accepts_list_weights(base_params):
    """Positional weights should line up with the stock columns, not fall back silently."""
    idx = pd.date_range("2022-01-03", periods=600, freq="B")
    returns = pd.DataFrame(
        {
            "A.NS": _garch_path(600, seed=4, **base_params).to_numpy(),
            "B.NS": _garch_path(600, seed=5, **base_params).to_numpy(),
            "^NSEI": _garch_path(600, seed=6, **base_params).to_numpy(),
        },
        index=idx,
    )
    result = forecast_portfolio_volatility(returns, [0.7, 0.3])
    assert result is not None
    assert set(result["per_stock"]) == {"A.NS", "B.NS"}
    assert result["portfolio"] is not None
