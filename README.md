# RiskLens FastAPI + Streamlit + Redis Stack

RiskLens is split into:
- `api/` FastAPI backend (risk engine + data services + CSV parsing)
- `frontend/` Streamlit UI (pure HTTP client)
- `redis/` cache layer (via Docker service)

## File Structure

- `docker-compose.yml`
- `.env.example`
- `api/`
  - `main.py`
  - `models.py`
  - `routers/`
    - `analyse.py`
    - `prices.py`
    - `upload.py`
  - `services/`
    - `metrics.py`
    - `data.py`
    - `parser.py`
  - `cache/`
    - `redis_client.py`
  - `requirements.txt`
  - `Dockerfile`
- `frontend/`
  - `app.py`
  - `requirements.txt`
  - `Dockerfile`

## Environment Setup

1. Copy environment template:

   `cp .env.example .env`

2. Edit `.env` and set your Alpha Vantage key:

   `ALPHA_VANTAGE_API_KEY=...`

## Run Locally with Docker Compose

From the project root (where `docker-compose.yml` exists):

`docker compose up --build`

Services:
- FastAPI: http://localhost:8000
- FastAPI docs: http://localhost:8000/docs
- Streamlit frontend: http://localhost:8501
- Redis: localhost:6379

## API Endpoints

- `POST /analyse`
  - Body: `PortfolioRequest`
  - Returns: `RiskReport`
- `POST /upload-csv`
  - Multipart CSV file upload
  - Parses holdings and returns `RiskReport`
- `GET /live-price/{ticker}`
  - Returns latest price and data source
- `GET /health`
  - Returns service and Redis health status

## Caching Behavior

- Historical prices (`prices:{ticker}:{start}:{end}`): TTL 6h
- Live prices (`live:{ticker}`): TTL 60s (market hours)
- Risk report (`risk:{portfolio_hash}`): TTL 30m

Redis failures are handled gracefully. If Redis is unavailable, API falls back to direct fetch/compute without crashing.
