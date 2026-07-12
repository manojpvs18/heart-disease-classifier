# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Heart Disease Risk Classifier — API Docker image
# Build:  docker build -t heart-disease-api:latest .
# Run:    docker run -p 8000:8000 heart-disease-api:latest
# ---------------------------------------------------------------------------
FROM python:3.12-slim

WORKDIR /app

# System deps (kept minimal for a small image)
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first (better layer caching — only rebuilds if
# requirements.txt changes, not on every code edit)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and the trained model artifact
COPY app/ ./app/
COPY model/ ./model/

# Non-root user for defense-in-depth
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

ENV MODEL_PATH=/app/model/best_model.joblib \
    MODEL_VERSION=heart-disease-lr-v1 \
    PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
