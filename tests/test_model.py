"""
tests/test_model.py
======================
Unit tests for heart_disease.model
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from heart_disease.model import (
    get_model_configs,
    build_pipeline,
    evaluate_predictions,
)
from heart_disease.features import select_features


@pytest.fixture
def toy_dataset():
    """Small but learnable synthetic dataset with the correct schema."""
    rng = np.random.RandomState(42)
    n = 60
    df = pd.DataFrame({
        "age": rng.randint(30, 75, n),
        "trestbps": rng.randint(100, 180, n),
        "chol": rng.randint(150, 350, n),
        "thalach": rng.randint(100, 190, n),
        "oldpeak": rng.uniform(0, 4, n),
        "ca": rng.randint(0, 4, n),
        "slope": rng.randint(1, 4, n),
        "sex": rng.randint(0, 2, n),
        "fbs": rng.randint(0, 2, n),
        "exang": rng.randint(0, 2, n),
        "cp": rng.randint(1, 5, n),
        "restecg": rng.randint(0, 3, n),
        "thal": rng.choice([3, 6, 7], n),
    })
    # target correlated with thalach (lower max HR -> higher disease risk)
    df["target"] = (df["thalach"] < df["thalach"].median()).astype(int)
    return df


class TestGetModelConfigs:
    def test_returns_expected_models(self):
        configs = get_model_configs()
        assert "Logistic Regression" in configs
        assert "Random Forest" in configs
        assert "Gradient Boosting" in configs

    def test_each_config_has_estimator_and_grid(self):
        configs = get_model_configs()
        for name, cfg in configs.items():
            assert "estimator" in cfg, f"{name} missing estimator"
            assert "param_grid" in cfg, f"{name} missing param_grid"
            assert isinstance(cfg["param_grid"], dict)


class TestBuildPipeline:
    def test_pipeline_has_prep_and_clf_steps(self):
        pipe = build_pipeline(LogisticRegression())
        assert list(pipe.named_steps.keys()) == ["prep", "clf"]

    def test_pipeline_fits_and_predicts(self, toy_dataset):
        X = select_features(toy_dataset)
        y = toy_dataset["target"]
        pipe = build_pipeline(LogisticRegression(max_iter=1000))
        pipe.fit(X, y)
        preds = pipe.predict(X)
        assert len(preds) == len(y)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_pipeline_predict_proba_in_valid_range(self, toy_dataset):
        X = select_features(toy_dataset)
        y = toy_dataset["target"]
        pipe = build_pipeline(LogisticRegression(max_iter=1000))
        pipe.fit(X, y)
        proba = pipe.predict_proba(X)[:, 1]
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_pipeline_learns_better_than_random(self, toy_dataset):
        """Sanity check: on this clearly-separable synthetic target, the
        model should achieve noticeably better than chance accuracy.
        """
        X = select_features(toy_dataset)
        y = toy_dataset["target"]
        pipe = build_pipeline(LogisticRegression(max_iter=1000))
        pipe.fit(X, y)
        acc = (pipe.predict(X) == y).mean()
        assert acc > 0.6


class TestEvaluatePredictions:
    def test_perfect_predictions_give_perfect_scores(self):
        y_true = np.array([0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 0, 1])
        y_proba = np.array([0.05, 0.95, 0.9, 0.1, 0.85])
        metrics = evaluate_predictions(y_true, y_pred, y_proba)
        assert metrics["accuracy"] == 1.0
        assert metrics["precision"] == 1.0
        assert metrics["recall"] == 1.0
        assert metrics["f1"] == 1.0
        assert metrics["roc_auc"] == 1.0

    def test_returns_all_expected_keys(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1])
        y_proba = np.array([0.2, 0.8, 0.6, 0.7])
        metrics = evaluate_predictions(y_true, y_pred, y_proba)
        expected_keys = {"accuracy", "precision", "recall", "f1", "roc_auc"}
        assert set(metrics.keys()) == expected_keys

    def test_metrics_are_within_valid_range(self):
        y_true = np.array([0, 1, 0, 1, 1, 0])
        y_pred = np.array([0, 1, 1, 1, 0, 0])
        y_proba = np.array([0.1, 0.9, 0.55, 0.6, 0.4, 0.3])
        metrics = evaluate_predictions(y_true, y_pred, y_proba)
        for name, value in metrics.items():
            assert 0.0 <= value <= 1.0, f"{name} out of [0,1] range: {value}"
