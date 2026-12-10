# RiskLens

A portfolio risk dashboard for Indian retail investors. Enter a few NSE tickers or upload your Groww transaction history, and RiskLens shows how risky the portfolio is, how it would have held up in past crashes, what the news is saying, and how the weights could be rebalanced.

It also supports US stocks against the S&P 500.

## What it does

- **Risk metrics**: annualised volatility, 1-day 95% VaR (historical and Monte Carlo), beta, Sharpe ratio, max drawdown and Jensen's alpha against the Nifty 50, all using your actual position weights
- **RiskLens Score**: a 0–100 summary built from five equally weighted parts (volatility, VaR, beta, max drawdown and diversification)
- **Groww import**: upload a CSV or Excel export; trades are matched FIFO to work out average cost, realised P&L and unrealised P&L
- **Stress tests**: replays your current weights through the 2008 crisis, the 2020 COVID crash and other past selloffs
- **Volatility forecast**: GARCH(1,1) per stock and for the whole portfolio, 5 days ahead
- **News sentiment**: Google News headlines scored with FinBERT, with a keyword fallback if the model can't load
- **Alerts**: flags a stock when its news is negative *and* its GARCH forecast is running above last month's realised volatility
- **Optimiser**: max-Sharpe or minimum-variance weights (long only), with the efficient frontier plotted from 5,000 random portfolios
- **Live prices**: Alpha Vantage quotes during market hours (paced for the free tier), yfinance closing prices otherwise

## How it's built

```
app.py              Streamlit dashboard (the main app; calls the Python modules directly)
risk/metrics.py     Risk engine: VaR, beta, GARCH, optimiser, stress tests, score
data/               yfinance + Alpha Vantage fetcher, Groww parser, news + sentiment
charts/             Plotly charts used by the dashboard
utils/helpers.py    Market settings (India / US) and Groww name → ticker mapping
api/                FastAPI service exposing the same engine over REST, with Redis caching
frontend/           Small Streamlit client that talks to the API
tests/              pytest suite (runs offline)
scripts/            Benchmark script
```

The dashboard and the API share the same risk engine (`risk/`, `data/`, `utils/`), so they compute identical numbers. The full-featured dashboard is `app.py`. The API is a separate service for anyone who wants the analysis over HTTP.

## Running it locally

Python 3.11+ recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # add your Alpha Vantage key (optional)
streamlit run app.py          # http://localhost:8501
```

Without an Alpha Vantage key, everything still works using yfinance closing prices. If `torch`/`transformers` don't install, sentiment falls back to keyword scoring.

### The API on its own

```bash
cd api
uvicorn main:app --reload     # http://localhost:8000/docs
```

Redis is optional when running like this. Without it, nothing is cached.

### API + Redis + thin frontend with Docker

```bash
cp .env.example .env
docker compose up --build
```

- API: http://localhost:8000/docs
- Frontend: http://localhost:8502 (8502 so it doesn't clash with the main app on 8501)
- Redis: localhost:6379

The API image leaves out `torch`/`transformers` to stay small, so `/v1/portfolio/sentiment` uses keyword scoring there.

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Service and Redis status |
| POST | `/analyse` | Full risk report for a list of holdings |
| POST | `/upload-csv` | Same report from a Groww CSV |
| GET | `/live-price/{ticker}` | Live quote in market hours, last close otherwise |
| POST | `/v1/portfolio/alpha` | Jensen's alpha, beta and information ratio for given tickers and weights |
| POST | `/v1/portfolio/sentiment` | News sentiment per ticker |

Example:

```bash
curl -X POST localhost:8000/analyse -H 'content-type: application/json' -d '{
  "holdings": [
    {"ticker": "RELIANCE.NS", "quantity": 10, "buy_price": 2400, "buy_date": "2023-01-10"},
    {"ticker": "TCS.NS", "quantity": 5, "buy_price": 3300, "buy_date": "2023-03-01"}
  ]
}'
```

**Caching (Redis):** price history for 6 hours, live quotes for 60 seconds, full risk reports for 30 minutes. If Redis is down, the API carries on without a cache.

## Methodology notes

- **Weights** come from the cost of each position (quantity × buy price).
- **Historical VaR** is the 5th percentile of daily weighted portfolio returns over the window (3 years by default, or from your first buy date).
- **Monte Carlo VaR** draws 10,000 scenarios from a multivariate normal fitted to the historical means and covariances. For multi-day horizons the mean and covariance are scaled by the number of days. Real returns have fatter tails than a normal distribution, so this can understate extreme losses.
- **Max drawdown** is measured on portfolio *returns*, so buying or selling shares doesn't show up as a gain or a loss.
- **Beta** is the sample covariance with the benchmark divided by the benchmark's sample variance.
- **Volatility alert**: the average 5-day GARCH forecast must be at least 20% above the last 21 trading days' realised volatility and above the long-run level. The second condition avoids false alarms after a quiet month, when GARCH forecasts naturally drift back up. The 20% and 21-day settings are heuristics, set in `risk/metrics.py`.
- **RiskLens Score**: each of the five parts scores 0–20 using fixed thresholds, and the parts are weighted equally. The weights are a simple, transparent starting point, not calibrated against outcomes.

## Tests

```bash
pytest
pytest --cov=risk --cov=data --cov=api --cov=utils --cov-report=term
```

180 tests run fully offline in a few seconds (network access is blocked inside the test run, and market data is mocked). The 4 FinBERT tests are skipped if `torch` isn't installed. Coverage of `risk/`, `data/`, `api/` and `utils/` is 82%. The Streamlit UI code in `app.py` and `charts/` isn't unit tested.

## Performance

`python scripts/benchmark.py` times the main computations on synthetic data. On an Apple Silicon MacBook:

- Monte Carlo VaR (10,000 simulations, 3 years of data): about 1.2 ms for 4 stocks, 3.5 ms for 25
- `POST /analyse` with market data mocked: about 5 ms, or 1 ms from the Redis cache

Real requests also include the yfinance download, which depends on your network.
