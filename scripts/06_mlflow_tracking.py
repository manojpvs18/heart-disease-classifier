"""
Task 3: Experiment Tracking with MLflow
==========================================
Wraps the Task 2 model-training workflow with MLflow experiment tracking.

Logs, for EVERY run (one per model):
  - Parameters: model name, hyperparameter search space, best hyperparameters
  - Metrics: 5-fold CV mean/std (accuracy, precision, recall, f1, roc_auc)
             + held-out test set metrics
             + per-fold metric history (step-indexed, for MLflow charts)
  - Artifacts: ROC curve, confusion matrix, tuning params (JSON), trained
               model (via mlflow.sklearn.log_model), fitted preprocessor

Usage:
    mlflow ui --backend-store-uri ./mlruns   # (after running this script)
    python 06_mlflow_tracking.py

Requirements:
    pip install mlflow
"""

import os
import sys
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, confusion_matrix
)

# ---------------------------------------------------------------------------
# MLflow import with graceful offline fallback (see mlflow_shim.py docstring)
# ---------------------------------------------------------------------------
try:
    import mlflow
    import mlflow.sklearn
    USING_REAL_MLFLOW = True
except ImportError:
    sys.path.insert(0, os.path.dirname(__file__))
    import mlflow_shim as mlflow
    USING_REAL_MLFLOW = False
    print("NOTE: real 'mlflow' package not found (offline environment).")
    print("      Falling back to a local MLflow-compatible shim so runs")
    print("      are still fully logged to disk under mlruns_local/.")
    print("      In an environment with internet access, `pip install mlflow`")
    print("      and this script will use the real MLflow tracking server.\n")

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
FIG_DIR = os.path.join(BASE_DIR, "figures")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(FIG_DIR, exist_ok=True)

RANDOM_STATE = 42
EXPERIMENT_NAME = "heart_disease_classification"

sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams["figure.dpi"] = 120


def load_data():
    X_train = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "X_train.csv"))
    X_test = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "X_test.csv"))
    y_train = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "y_train.csv")).squeeze()
    y_test = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "y_test.csv")).squeeze()
    preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.joblib"))
    return X_train, X_test, y_train, y_test, preprocessor


MODEL_CONFIGS = {
    "logistic_regression": {
        "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "param_grid": {"clf__C": [0.01, 0.1, 1, 10, 100], "clf__solver": ["lbfgs"]},
    },
    "random_forest": {
        "estimator": RandomForestClassifier(random_state=RANDOM_STATE),
        "param_grid": {
            "clf__n_estimators": [100, 200, 300],
            "clf__max_depth": [3, 5, 7, None],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4],
        },
    },
    "gradient_boosting": {
        "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "param_grid": {
            "clf__n_estimators": [100, 200],
            "clf__learning_rate": [0.01, 0.05, 0.1],
            "clf__max_depth": [2, 3, 4],
        },
    },
}

CV_SCORING = {"accuracy": "accuracy", "precision": "precision",
              "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}


def make_roc_plot(model_name, y_test, y_proba, auc, out_path):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(5.5, 5))
    plt.plot(fpr, tpr, color="#4C72B0", linewidth=2, label=f"AUC={auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve — {model_name}", fontweight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def make_confusion_plot(model_name, y_test, y_pred, out_path):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"])
    plt.title(f"Confusion Matrix — {model_name}", fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def run_experiment(name, config, preprocessor, X_train, y_train, X_test, y_test, cv):
    with mlflow.start_run(run_name=name) as run:
        print(f"\n{'='*60}\nMLflow run: {name}  (run_id={run.info.run_id})\n{'='*60}")

        # ---- Log static params: model + search space ----
        mlflow.log_param("model_type", name)
        mlflow.log_param("cv_folds", cv.get_n_splits())
        mlflow.log_param("search_space", json.dumps(config["param_grid"]))
        mlflow.log_param("scoring_metric", "roc_auc")
        mlflow.log_param("train_rows", X_train.shape[0])
        mlflow.log_param("test_rows", X_test.shape[0])
        mlflow.log_param("n_features_raw", X_train.shape[1])

        # ---- Hyperparameter tuning ----
        pipe = Pipeline([("prep", preprocessor), ("clf", config["estimator"])])
        grid = GridSearchCV(pipe, config["param_grid"], scoring="roc_auc",
                             cv=cv, n_jobs=-1, refit=True)
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_

        # ---- Log best hyperparameters found ----
        for k, v in grid.best_params_.items():
            mlflow.log_param(f"best_{k}", v)
        mlflow.log_metric("best_cv_roc_auc", grid.best_score_)

        # ---- Cross-validation metrics (mean/std + per-fold history) ----
        cv_scores = cross_validate(best_model, X_train, y_train, cv=cv,
                                    scoring=CV_SCORING, n_jobs=-1)
        for metric in CV_SCORING:
            fold_scores = cv_scores[f"test_{metric}"]
            mlflow.log_metric(f"cv_{metric}_mean", fold_scores.mean())
            mlflow.log_metric(f"cv_{metric}_std", fold_scores.std())
            for fold_idx, score in enumerate(fold_scores):
                mlflow.log_metric(f"cv_{metric}_by_fold", score, step=fold_idx)

        # ---- Test set evaluation ----
        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)[:, 1]
        test_metrics = {
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred),
            "test_recall": recall_score(y_test, y_pred),
            "test_f1": f1_score(y_test, y_pred),
            "test_roc_auc": roc_auc_score(y_test, y_proba),
        }
        mlflow.log_metrics(test_metrics)

        print(f"Best params: {grid.best_params_}")
        print(f"CV ROC-AUC: {grid.best_score_:.4f}  |  Test ROC-AUC: {test_metrics['test_roc_auc']:.4f}")

        # ---- Plots as artifacts ----
        roc_path = os.path.join(FIG_DIR, f"mlflow_{name}_roc.png")
        cm_path = os.path.join(FIG_DIR, f"mlflow_{name}_confusion.png")
        make_roc_plot(name, y_test, y_proba, test_metrics["test_roc_auc"], roc_path)
        make_confusion_plot(name, y_test, y_pred, cm_path)
        mlflow.log_artifact(roc_path, artifact_path="plots")
        mlflow.log_artifact(cm_path, artifact_path="plots")

        # ---- Tuning log + model as artifacts ----
        mlflow.log_dict(grid.best_params_, "best_params.json")
        mlflow.log_dict(test_metrics, "test_metrics.json")
        mlflow.sklearn.log_model(best_model, name="model")

        return {
            "run_id": run.info.run_id,
            "best_params": grid.best_params_,
            "cv_roc_auc": grid.best_score_,
            "test_metrics": test_metrics,
        }


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, preprocessor = load_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    mlflow.set_experiment(EXPERIMENT_NAME)

    all_runs = {}
    for name, config in MODEL_CONFIGS.items():
        all_runs[name] = run_experiment(
            name, config, preprocessor, X_train, y_train, X_test, y_test, cv
        )

    # ---- Summary of all logged runs ----
    print(f"\n{'='*60}\nEXPERIMENT TRACKING SUMMARY\n{'='*60}")
    summary_df = pd.DataFrame({
        name: {"run_id": r["run_id"], "cv_roc_auc": r["cv_roc_auc"],
               **r["test_metrics"]}
        for name, r in all_runs.items()
    }).T
    print(summary_df)

    summary_path = os.path.join(BASE_DIR, "mlflow_runs_summary.csv")
    summary_df.to_csv(summary_path)
    print(f"\nSaved run summary: {summary_path}")

    if USING_REAL_MLFLOW:
        print("\nLaunch the MLflow UI to explore runs interactively:")
        print("  mlflow ui --backend-store-uri ./mlruns")
    else:
        print("\nRuns logged locally under: mlruns_local/")
        print("(Install 'mlflow' + rerun this script to use the real MLflow UI.)")
