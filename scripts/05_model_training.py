"""
Task 2b: Model Development, Tuning & Evaluation
==================================================
- Builds 3 classification pipelines: Logistic Regression, Random Forest,
  Gradient Boosting (all wrapped with the fitted preprocessor)
- Tunes hyperparameters via GridSearchCV (5-fold stratified CV, ROC-AUC scoring)
- Evaluates each tuned model with 5-fold CV + held-out test set:
  accuracy, precision, recall, F1, ROC-AUC
- Saves comparison plots (ROC curves, confusion matrices) and the best model
"""

import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, confusion_matrix, classification_report
)

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
MODEL_DIR = os.path.join(BASE_DIR, "models")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

RANDOM_STATE = 42
sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams["figure.dpi"] = 120


def load_data():
    X_train = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "X_train.csv"))
    X_test = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "X_test.csv"))
    y_train = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "y_train.csv")).squeeze()
    y_test = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "y_test.csv")).squeeze()
    preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.joblib"))
    return X_train, X_test, y_train, y_test, preprocessor


# ---------------------------------------------------------------------------
# Model definitions + hyperparameter search grids
# ---------------------------------------------------------------------------
MODEL_CONFIGS = {
    "Logistic Regression": {
        "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "param_grid": {
            "clf__C": [0.01, 0.1, 1, 10, 100],
            "clf__solver": ["lbfgs"],
        },
    },
    "Random Forest": {
        "estimator": RandomForestClassifier(random_state=RANDOM_STATE),
        "param_grid": {
            "clf__n_estimators": [100, 200, 300],
            "clf__max_depth": [3, 5, 7, None],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4],
        },
    },
    "Gradient Boosting": {
        "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "param_grid": {
            "clf__n_estimators": [100, 200],
            "clf__learning_rate": [0.01, 0.05, 0.1],
            "clf__max_depth": [2, 3, 4],
        },
    },
}

CV_METRICS = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def tune_and_train(name, config, preprocessor, X_train, y_train, cv):
    pipe = Pipeline([("prep", preprocessor), ("clf", config["estimator"])])

    grid = GridSearchCV(
        pipe, config["param_grid"], scoring="roc_auc", cv=cv,
        n_jobs=-1, refit=True
    )
    grid.fit(X_train, y_train)

    print(f"\n{'='*60}\n{name}\n{'='*60}")
    print(f"Best params: {grid.best_params_}")
    print(f"Best CV ROC-AUC: {grid.best_score_:.4f}")

    return grid.best_estimator_, grid.best_params_, grid.best_score_


def cross_validate_model(name, best_estimator, X_train, y_train, cv):
    scores = cross_validate(best_estimator, X_train, y_train, cv=cv, scoring=CV_METRICS, n_jobs=-1)
    summary = {m: (scores[f"test_{m}"].mean(), scores[f"test_{m}"].std()) for m in CV_METRICS}
    print(f"\n5-Fold CV results for {name}:")
    for m, (mean, std) in summary.items():
        print(f"  {m:10s}: {mean:.4f} (+/- {std:.4f})")
    return summary


def evaluate_on_test(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    print(f"\nTest set performance — {name}:")
    for k, v in metrics.items():
        print(f"  {k:10s}: {v:.4f}")
    print(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"]))

    return metrics, y_pred, y_proba


def plot_roc_curves(results, y_test, out_name="07_roc_curves.png"):
    plt.figure(figsize=(7, 6))
    colors = ["#4C72B0", "#C44E52", "#55A868"]
    for (name, r), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
        auc = r["test_metrics"]["roc_auc"]
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, linewidth=2)

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison — Test Set", fontweight="bold", fontsize=14)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight")
    plt.close()
    print(f"Saved {out_name}")


def plot_confusion_matrices(results, y_test, out_name="08_confusion_matrices.png"):
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.5))
    if len(results) == 1:
        axes = [axes]

    for ax, (name, r) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, r["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False,
                    xticklabels=["No Disease", "Disease"],
                    yticklabels=["No Disease", "Disease"])
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.suptitle("Confusion Matrices — Test Set", fontsize=14, fontweight="bold", y=1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight")
    plt.close()
    print(f"Saved {out_name}")


def plot_model_comparison_bar(results, out_name="09_model_comparison.png"):
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    df = pd.DataFrame({name: r["test_metrics"] for name, r in results.items()}).T
    df = df[metrics]

    ax = df.plot(kind="bar", figsize=(11, 5.5), colormap="viridis", edgecolor="black")
    ax.set_title("Model Performance Comparison (Test Set)", fontweight="bold", fontsize=14)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", ncol=5, fontsize=9)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight")
    plt.close()
    print(f"Saved {out_name}")


def plot_feature_importance(model, preprocessor, out_name="10_feature_importance_rf.png"):
    """Feature importance from the Random Forest model (if available)."""
    clf = model.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return
    feature_names = preprocessor.get_feature_names_out()
    importances = pd.Series(clf.feature_importances_, index=feature_names).sort_values(ascending=True)

    plt.figure(figsize=(9, 7))
    importances.plot(kind="barh", color="#4C72B0", edgecolor="black")
    plt.title("Random Forest Feature Importance", fontweight="bold", fontsize=14)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), bbox_inches="tight")
    plt.close()
    print(f"Saved {out_name}")


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, preprocessor = load_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = {}
    tuning_log = {}

    for name, config in MODEL_CONFIGS.items():
        best_model, best_params, best_cv_auc = tune_and_train(
            name, config, preprocessor, X_train, y_train, cv
        )
        cv_summary = cross_validate_model(name, best_model, X_train, y_train, cv)
        test_metrics, y_pred, y_proba = evaluate_on_test(name, best_model, X_test, y_test)

        results[name] = {
            "model": best_model,
            "best_params": best_params,
            "cv_summary": cv_summary,
            "test_metrics": test_metrics,
            "y_pred": y_pred,
            "y_proba": y_proba,
        }
        tuning_log[name] = {
            "best_params": best_params,
            "cv_roc_auc_mean": cv_summary["roc_auc"][0],
            "cv_roc_auc_std": cv_summary["roc_auc"][1],
            "test_metrics": test_metrics,
        }

    # -------------------- Visual comparisons --------------------
    plot_roc_curves(results, y_test)
    plot_confusion_matrices(results, y_test)
    plot_model_comparison_bar(results)
    plot_feature_importance(results["Random Forest"]["model"], preprocessor)

    # -------------------- Select + persist best model --------------------
    best_name = max(results, key=lambda n: results[n]["test_metrics"]["roc_auc"])
    best_model = results[best_name]["model"]
    print(f"\n{'='*60}\nBEST MODEL: {best_name} (Test ROC-AUC = {results[best_name]['test_metrics']['roc_auc']:.4f})\n{'='*60}")

    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.joblib"))
    joblib.dump(results, os.path.join(MODEL_DIR, "all_results.joblib"))

    with open(os.path.join(MODEL_DIR, "tuning_log.json"), "w") as f:
        json.dump(tuning_log, f, indent=2, default=str)

    with open(os.path.join(MODEL_DIR, "best_model_name.txt"), "w") as f:
        f.write(best_name)

    print("\nSaved: best_model.joblib, all_results.joblib, tuning_log.json")
