"""
tests/test_predict.py
========================
Unit tests for heart_disease.predict
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from heart_disease.predict import validate_input, predict
from heart_disease.model import build_pipeline
from heart_disease.features import select_features, ALL_FEATURES


@pytest.fixture
def fitted_model():
    rng = np.random.RandomState(0)
    n = 40
    df = pd.DataFrame({
        "age": rng.randint(30, 75, n), "trestbps": rng.randint(100, 180, n),
        "chol": rng.randint(150, 350, n), "thalach": rng.randint(100, 190, n),
        "oldpeak": rng.uniform(0, 4, n), "ca": rng.randint(0, 4, n),
        "slope": rng.randint(1, 4, n), "sex": rng.randint(0, 2, n),
        "fbs": rng.randint(0, 2, n), "exang": rng.randint(0, 2, n),
        "cp": rng.randint(1, 5, n), "restecg": rng.randint(0, 3, n),
        "thal": rng.choice([3, 6, 7], n),
    })
    y = (df["thalach"] < df["thalach"].median()).astype(int)
    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(select_features(df.assign(target=y)), y)
    return pipe


@pytest.fixture
def one_patient():
    return pd.DataFrame([{
        "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233,
        "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
        "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
    }])


class TestValidateInput:
    def test_passes_with_all_columns_present(self, one_patient):
        result = validate_input(one_patient)
        assert list(result.columns) == ALL_FEATURES

    def test_raises_on_missing_column(self, one_patient):
        incomplete = one_patient.drop(columns=["age"])
        with pytest.raises(ValueError, match="age"):
            validate_input(incomplete)

    def test_raises_lists_all_missing_columns(self, one_patient):
        incomplete = one_patient.drop(columns=["age", "chol"])
        with pytest.raises(ValueError) as exc_info:
            validate_input(incomplete)
        assert "age" in str(exc_info.value)
        assert "chol" in str(exc_info.value)

    def test_reorders_columns_to_canonical_order(self, one_patient):
        shuffled = one_patient[one_patient.columns[::-1]]
        result = validate_input(shuffled)
        assert list(result.columns) == ALL_FEATURES


class TestPredict:
    def test_output_has_prediction_columns(self, fitted_model, one_patient):
        result = predict(fitted_model, one_patient)
        assert "predicted_class" in result.columns
        assert "disease_probability" in result.columns
        assert "risk_label" in result.columns

    def test_predicted_class_is_binary(self, fitted_model, one_patient):
        result = predict(fitted_model, one_patient)
        assert result["predicted_class"].iloc[0] in (0, 1)

    def test_probability_in_valid_range(self, fitted_model, one_patient):
        result = predict(fitted_model, one_patient)
        prob = result["disease_probability"].iloc[0]
        assert 0.0 <= prob <= 1.0

    def test_risk_label_matches_probability_band(self, fitted_model, one_patient):
        result = predict(fitted_model, one_patient)
        prob = result["disease_probability"].iloc[0]
        label = result["risk_label"].iloc[0]
        if prob <= 0.33:
            assert label == "Low"
        elif prob <= 0.66:
            assert label == "Moderate"
        else:
            assert label == "High"

    def test_batch_prediction_preserves_row_count(self, fitted_model, one_patient):
        batch = pd.concat([one_patient] * 5, ignore_index=True)
        result = predict(fitted_model, batch)
        assert len(result) == 5

    def test_predict_raises_on_invalid_input(self, fitted_model, one_patient):
        bad_input = one_patient.drop(columns=["thal"])
        with pytest.raises(ValueError):
            predict(fitted_model, bad_input)
