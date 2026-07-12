"""
heart_disease.model
======================
Importable model-building and evaluation functions.
(Refactored from scripts/05_model_training.py.)
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

from heart_disease.features import build_preprocessor

RANDOM_STATE = 42


def get_model_configs():
    """Return the model + hyperparameter-grid configuration used for tuning."""
    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "param_grid": {"clf__C": [0.01, 0.1, 1, 10, 100], "clf__solver": ["lbfgs"]},
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [3, 5, None],
                "clf__min_samples_split": [2, 5],
            },
        },
        "Gradient Boosting": {
            "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "clf__n_estimators": [100],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [2, 3],
            },
        },
    }


def build_pipeline(estimator) -> Pipeline:
    """Wrap the given classifier with the standard preprocessing pipeline."""
    return Pipeline([("prep", build_preprocessor()), ("clf", estimator)])


def evaluate_predictions(y_true, y_pred, y_proba) -> dict:
    """Compute the standard classification metric set used across this project."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }
