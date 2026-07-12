"""
tests/test_api.py
====================
Tests for the FastAPI application using FastAPI's TestClient (starlette's
in-process test client — no real server/network needed to run these).
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

SAMPLE_PATIENT = {
    "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233,
    "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
    "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
}


class TestHealth:
    def test_health_returns_200(self):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_reports_model_loaded(self):
        resp = client.get("/health")
        assert resp.json()["model_loaded"] is True


class TestRoot:
    def test_root_lists_endpoints(self):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "/predict" in resp.json()["endpoints"]


class TestPredict:
    def test_predict_returns_200(self):
        resp = client.post("/predict", json=SAMPLE_PATIENT)
        assert resp.status_code == 200

    def test_predict_response_schema(self):
        resp = client.post("/predict", json=SAMPLE_PATIENT)
        body = resp.json()
        for key in ["prediction", "label", "confidence", "disease_probability",
                    "risk_label", "model_version", "latency_ms"]:
            assert key in body

    def test_predict_class_is_binary(self):
        resp = client.post("/predict", json=SAMPLE_PATIENT)
        assert resp.json()["prediction"] in (0, 1)

    def test_predict_confidence_in_valid_range(self):
        resp = client.post("/predict", json=SAMPLE_PATIENT)
        confidence = resp.json()["confidence"]
        assert 0.0 <= confidence <= 1.0

    def test_predict_rejects_missing_field(self):
        incomplete = {k: v for k, v in SAMPLE_PATIENT.items() if k != "age"}
        resp = client.post("/predict", json=incomplete)
        assert resp.status_code == 422  # FastAPI validation error

    def test_predict_rejects_invalid_cp_value(self):
        bad_patient = {**SAMPLE_PATIENT, "cp": 99}
        resp = client.post("/predict", json=bad_patient)
        assert resp.status_code == 422

    def test_predict_rejects_out_of_range_age(self):
        bad_patient = {**SAMPLE_PATIENT, "age": -5}
        resp = client.post("/predict", json=bad_patient)
        assert resp.status_code == 422


class TestPredictBatch:
    def test_batch_predict_returns_all_results(self):
        payload = {"patients": [SAMPLE_PATIENT, SAMPLE_PATIENT, SAMPLE_PATIENT]}
        resp = client.post("/predict/batch", json=payload)
        assert resp.status_code == 200
        assert resp.json()["count"] == 3
        assert len(resp.json()["predictions"]) == 3

    def test_batch_predict_rejects_empty_list(self):
        resp = client.post("/predict/batch", json={"patients": []})
        assert resp.status_code == 400


class TestMetrics:
    def test_metrics_endpoint_returns_prometheus_format(self):
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert "api_requests_total" in resp.text
