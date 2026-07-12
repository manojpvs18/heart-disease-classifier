"""
app/main.py
=============
FastAPI serving layer for the Heart Disease Risk Classifier.

Endpoints:
    POST /predict        - single patient prediction
    POST /predict/batch   - batch prediction
    GET  /health          - liveness/readiness probe (used by Docker/K8s)
    GET  /metrics         - Prometheus scrape endpoint (Task 8)
    GET  /                - basic API info

Run locally:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

Run in Docker:
    see ../Dockerfile
"""

import time
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from app.schemas import (
    PatientFeatures, PredictionResponse,
    BatchPredictionRequest, BatchPredictionResponse, HealthResponse,
)
from app.model_loader import load_model, predict_one, is_loaded, MODEL_VERSION
from app.logging_config import setup_logging, log_request

logger = setup_logging()

app = FastAPI(
    title="Heart Disease Risk Classifier API",
    description="Predicts heart disease risk from 13 clinical features.",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Prometheus metrics (Task 8: Monitoring)
# ---------------------------------------------------------------------------
REQUEST_COUNT = Counter(
    "api_requests_total", "Total API requests", ["method", "endpoint", "status_code"]
)
REQUEST_LATENCY = Histogram(
    "api_request_latency_seconds", "Request latency in seconds", ["endpoint"]
)
PREDICTION_COUNT = Counter(
    "predictions_total", "Total predictions made, by predicted class", ["predicted_class"]
)


@app.on_event("startup")
def startup_event():
    load_model()
    logger.info(f"Model loaded successfully: {MODEL_VERSION}")


@app.middleware("http")
async def logging_and_metrics_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = (time.perf_counter() - start) * 1000
    latency_s = latency_ms / 1000

    endpoint = request.url.path
    REQUEST_COUNT.labels(
        method=request.method, endpoint=endpoint, status_code=response.status_code
    ).inc()
    REQUEST_LATENCY.labels(endpoint=endpoint).observe(latency_s)

    log_request(
        logger, method=request.method, path=endpoint,
        status_code=response.status_code, latency_ms=latency_ms,
        extra={"client_ip": request.client.host if request.client else None},
    )
    return response


@app.get("/", tags=["Info"])
def root():
    return {
        "service": "Heart Disease Risk Classifier API",
        "version": "1.0.0",
        "model_version": MODEL_VERSION,
        "endpoints": ["/predict", "/predict/batch", "/health", "/metrics", "/docs"],
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
def health():
    load_model()
    return HealthResponse(
        status="healthy" if is_loaded() else "model_not_loaded",
        model_loaded=is_loaded(),
        model_version=MODEL_VERSION,
    )


@app.get("/metrics", tags=["Monitoring"])
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(patient: PatientFeatures):
    try:
        result = predict_one(patient.model_dump())
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    PREDICTION_COUNT.labels(predicted_class=str(result["prediction"])).inc()
    return PredictionResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(payload: BatchPredictionRequest):
    if not payload.patients:
        raise HTTPException(status_code=400, detail="patients list cannot be empty")
    if len(payload.patients) > 500:
        raise HTTPException(status_code=400, detail="Batch size limited to 500 patients")

    results = []
    for patient in payload.patients:
        try:
            result = predict_one(patient.model_dump())
            PREDICTION_COUNT.labels(predicted_class=str(result["prediction"])).inc()
            results.append(PredictionResponse(**result))
        except Exception as e:
            logger.error(f"Batch prediction failed for a record: {e}")
            raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    return BatchPredictionResponse(predictions=results, count=len(results))
