"""
app/model_loader.py
======================
Loads the packaged model pipeline once at API startup and exposes a
single `predict_one` function used by the /predict endpoint.
"""

import os
import time
import joblib
import pandas as pd

MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "..", "model", "best_model.joblib"),
)
MODEL_VERSION = os.environ.get("MODEL_VERSION", "heart-disease-lr-v1")

FEATURE_ORDER = [
    "age", "trestbps", "chol", "thalach", "oldpeak", "ca", "slope",
    "sex", "fbs", "exang", "cp", "restecg", "thal",
]

_model = None


def load_model():
    """Load (and cache) the trained pipeline. Called once at API startup."""
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def is_loaded() -> bool:
    return _model is not None


def risk_band(probability: float) -> str:
    if probability <= 0.33:
        return "Low"
    elif probability <= 0.66:
        return "Moderate"
    return "High"


def predict_one(patient: dict) -> dict:
    """Run inference for a single patient record (as a plain dict) and
    return a fully-formed prediction result dict, including latency.
    """
    model = load_model()
    start = time.perf_counter()

    df = pd.DataFrame([patient])[FEATURE_ORDER]
    proba = float(model.predict_proba(df)[0, 1])
    pred = int(model.predict(df)[0])
    confidence = proba if pred == 1 else (1 - proba)

    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "prediction": pred,
        "label": "Disease Present" if pred == 1 else "No Disease",
        "confidence": round(confidence, 4),
        "disease_probability": round(proba, 4),
        "risk_label": risk_band(proba),
        "model_version": MODEL_VERSION,
        "latency_ms": round(latency_ms, 3),
    }
