# RiskLens: Portfolio Risk Analysis Engine

RiskLens is a comprehensive portfolio risk analysis and backtesting platform that integrates real-time market data, statistical risk modeling, and interactive visualization. The system is designed for quantitative analysis of equity portfolios with support for scenario analysis, stress testing, and sentiment analysis.

## Overview

RiskLens is architected as a distributed microservices application with the following components:

- **Backend API** (`api/`): FastAPI REST service exposing risk computation, data fetching, and portfolio analysis endpoints
- **Frontend UI** (`frontend/`): Streamlit-based interactive web application for portfolio visualization and analysis
- **Data Layer** (`data/`): Market data fetching, CSV parsing, and sentiment analysis
- **Risk Engine** (`risk/`): Core quantitative models for risk metrics and alert generation
- **Caching Layer**: Redis-backed distributed cache with configurable TTLs for performance optimization
- **Charting System** (`charts/`): Specialized visualization modules for risk metrics, performance curves, and market data

## Technology Stack

- **Backend Framework**: FastAPI (Python 3.8+)
- **Frontend Framework**: Streamlit
- **Caching**: Redis (via Docker)
- **Data Fetching**: Alpha Vantage API
- **Testing**: pytest with coverage reporting
- **Containerization**: Docker & Docker Compose
- **Quantitative Libraries**: NumPy, Pandas, SciPy (for statistical analysis)

## Architecture

### Backend (`api/`)

**Main Components:**
- `main.py`: FastAPI application entry point with middleware and route registration
- `models.py`: Pydantic data models for request/response validation
- `routers/`:
  - `analyse.py`: Portfolio risk analysis endpoints
  - `prices.py`: Market data and pricing endpoints
  - `upload.py`: CSV file upload and portfolio parsing endpoints
  - `alpha.py`: Alpha Vantage API integration
- `services/`:
  - `metrics.py`: Risk metric calculations (volatility, correlation, VaR, Sharpe ratio, etc.)
  - `data.py`: Portfolio data management and retrieval
  - `parser.py`: CSV parsing and data validation
- `cache/`: Redis client with connection pooling and error handling

### Frontend (`frontend/`)

Streamlit-based single-page application serving as HTTP client to the backend API. Provides:
- Portfolio upload and management
- Risk metric visualization
- Real-time price monitoring
- Interactive charting and scenario analysis

### Data Layer (`data/`)

- `fetcher.py`: Market data retrieval from Alpha Vantage API
- `csv_parser.py`: Portfolio CSV ingestion and validation
- `sentiment.py`: Sentiment analysis for holdings

### Risk Engine (`risk/`)

- `metrics.py`: Portfolio risk calculations (volatility, beta, correlation matrix, VaR, ES, etc.)
- `alerts.py`: Risk threshold monitoring and alert generation

### Visualization (`charts/`)

Specialized charting modules:
- `alpha_chart.py`: Alpha decomposition visualization
- `equity_curve.py`: Cumulative returns curves
- `frontier_chart.py`: Efficient frontier analysis
- `garch_chart.py`: GARCH volatility modeling
- `monte_carlo_chart.py`: Monte Carlo simulation results
- `sentiment_chart.py`: Sentiment score distribution
- `stress_chart.py`: Stress test scenario results
- `volatility_bar.py`: Volatility comparison charts

## Project Structure

```
risklens/
├── api/                          # FastAPI backend
│   ├── main.py
│   ├── models.py
│   ├── routers/                  # API route handlers
│   ├── services/                 # Business logic
│   ├── cache/                    # Redis integration
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/                     # Streamlit UI
│   ├── app.py
│   ├── requirements.txt
│   └── Dockerfile
├── data/                         # Data layer
│   ├── fetcher.py
│   ├── csv_parser.py
│   └── sentiment.py
├── risk/                         # Risk engine
│   ├── metrics.py
│   └── alerts.py
├── charts/                       # Visualization modules
├── tests/                        # pytest test suite
├── utils/                        # Helper utilities
├── docker-compose.yml
├── pytest.ini
└── requirements.txt
```

## Installation & Setup

### Prerequisites

- Docker & Docker Compose
- Python 3.8+
- Alpha Vantage API key (free tier available)

### Local Development Setup

1. Clone the repository and navigate to project root
2. Create environment file:
   ```bash
   cp .env.example .env
   ```
3. Configure Alpha Vantage API key in `.env`:
   ```
   ALPHA_VANTAGE_API_KEY=your_api_key_here
   ```

### Running with Docker Compose

Start all services from project root:

```bash
docker compose up --build
```

Services will be available at:
- **FastAPI Backend**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs
- **Streamlit Frontend**: http://localhost:8501
- **Redis**: localhost:6379

## API Specification

### Core Endpoints

#### Portfolio Analysis
```
POST /analyse
```
Compute risk metrics for a portfolio.

**Request**: `PortfolioRequest` object with holdings and weights
**Response**: `RiskReport` containing volatility, correlation matrix, Value-at-Risk, Sharpe ratio, and other metrics

#### CSV Upload
```
POST /upload-csv
```
Upload and parse portfolio CSV file.

**Request**: Multipart form data with CSV file
**Response**: `RiskReport` with parsed holdings analysis

#### Market Data
```
GET /live-price/{ticker}
GET /prices/{ticker}/{start_date}/{end_date}
```
Retrieve current and historical price data.

**Response**: Price data with source attribution

#### Health Check
```
GET /health
```
Verify API and Redis service health.

**Response**: Service status and Redis connectivity status

## Caching Strategy

Redis distributed cache with intelligent TTL management:

| Key Pattern | Data | TTL |
|---|---|---|
| `prices:{ticker}:{start}:{end}` | Historical price series | 6 hours |
| `live:{ticker}` | Current market prices | 60 seconds |
| `risk:{portfolio_hash}` | Computed risk report | 30 minutes |

**Resilience**: API gracefully degrades if Redis is unavailable, falling back to direct computation without service interruption.

## Testing

Run test suite:

```bash
pytest
```

Generate coverage report:

```bash
pytest --cov=api --cov=data --cov=risk htmlcov/
```

Coverage reports are generated in `htmlcov/` directory.

## Key Features

- **Real-time Risk Metrics**: Compute portfolio volatility, correlation, VaR, CVaR
- **Scenario Analysis**: Stress test portfolios against historical market scenarios
- **Monte Carlo Simulation**: Generate probabilistic return distributions
- **Efficient Frontier**: Calculate optimal portfolio allocations
- **Performance Attribution**: Alpha/beta decomposition and contribution analysis
- **Sentiment Integration**: Market sentiment scoring for holdings
- **CSV Portfolio Import**: Bulk upload and parsing of portfolio holdings
- **Interactive Dashboards**: Real-time visualization of metrics and alerts
- **Fault Tolerance**: Graceful degradation with caching layer fallback

## Development Workflow

- Backend changes require API restart: `docker compose restart api`
- Frontend auto-reloads on file changes
- Add dependencies to respective `requirements.txt` and rebuild: `docker compose up --build`
- Run tests locally: `pytest` (requires local environment setup)

## Production Deployment

For production deployment:
- Set `ALPHA_VANTAGE_API_KEY` via secrets management system
- Configure Redis with persistence and replication
- Use environment-specific `.env` files
- Enable API rate limiting and authentication
- Set up monitoring and alerting on service health endpoints
