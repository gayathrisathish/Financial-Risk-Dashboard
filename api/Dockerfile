# Build from the repo root (see docker-compose.yml) so the shared
# risk/, data/ and utils/ packages can be copied in next to the API code.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/app/api

WORKDIR /app/api

COPY api/requirements.txt /app/api/requirements.txt
RUN pip install --no-cache-dir -r /app/api/requirements.txt

COPY risk/ /app/risk/
COPY data/ /app/data/
COPY utils/ /app/utils/
COPY api/ /app/api/

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
