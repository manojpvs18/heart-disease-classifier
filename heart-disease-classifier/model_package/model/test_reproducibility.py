"""
test_reproducibility.py
==========================
Verifies that the packaged model produces IDENTICAL predictions every time
it is loaded fresh and re-run on the same data — the core guarantee of a
reproducible ML artifact.

Checks performed:
  1. Load the model twice (simulating two separate processes/sessions) and
     confirm predictions match exactly.
  2. Recompute the test-set metrics from Task 2 and confirm they match the
     originally reported values (catches silent drift from library version
     changes, non-determinism, or a corrupted/re-saved artifact).

Usage:
    python test_reproducibility.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

MODEL_DIR = os.path.dirname(__file__)
BASE_DIR = os.path.join(MODEL_DIR, "..")

EXPECTED_TEST_METRICS = {
    "accuracy": 0.9016393442622951,
    "roc_auc": 0.9567099567099566,
}
TOLERANCE = 1e-6


def main():
    X_test = pd.read_csv(os.path.join(BASE_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(BASE_DIR, "y_test.csv")).squeeze()

    # ---- Check 1: two independent loads give identical predictions ----
    model_a = joblib.load(os.path.join(MODEL_DIR, "best_model.joblib"))
    model_b = joblib.load(os.path.join(MODEL_DIR, "best_model.joblib"))

    preds_a = model_a.predict_proba(X_test)[:, 1]
    preds_b = model_b.predict_proba(X_test)[:, 1]

    identical = np.allclose(preds_a, preds_b, atol=1e-12)
    print(f"[Check 1] Two fresh loads produce identical predictions: {'PASS' if identical else 'FAIL'}")
    assert identical, "Model is non-deterministic across reloads!"

    # ---- Check 2: metrics match originally reported Task 2 values ----
    y_pred = model_a.predict(X_test)
    y_proba = model_a.predict_proba(X_test)[:, 1]

    actual_metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    print("\n[Check 2] Metric reproduction vs. originally reported values:")
    all_match = True
    for metric, expected in EXPECTED_TEST_METRICS.items():
        actual = actual_metrics[metric]
        match = abs(actual - expected) < TOLERANCE
        all_match &= match
        status = "PASS" if match else "FAIL"
        print(f"  {metric:10s}: expected={expected:.6f}  actual={actual:.6f}  [{status}]")

    print(f"\nOverall reproducibility check: {'PASS' if (identical and all_match) else 'FAIL'}")


if __name__ == "__main__":
    main()
