"""
manual_verification.py
=========================
NOTE: This is NOT part of the test suite deliverable. It exists only
because the sandbox used to build this project has no internet access,
so `pytest` itself could not be `pip install`-ed here to actually execute
tests/*.py.

This script re-exercises the same underlying source-code logic that
tests/*.py targets, using plain `assert` statements, so the code's
correctness could be verified in this environment before hand-off.
In any normal environment (including GitHub Actions), simply run:

    pip install -r requirements-dev.txt
    pytest tests/ -v

...and the real test suite in tests/ will execute directly.
"""

import sys
import os
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from heart_disease.data_processing import (
    binarize_target, impute_missing, clip_outliers, clean_and_encode,
    CATEGORICAL_COLS, NUMERIC_COLS,
)
from heart_disease.features import build_preprocessor, select_features, ALL_FEATURES
from heart_disease.model import get_model_configs, build_pipeline, evaluate_predictions
from heart_disease.predict import validate_input, predict
from sklearn.linear_model import LogisticRegression

passed, failed = 0, 0


def check(name, condition):
    global passed, failed
    if condition:
        print(f"  PASS  {name}")
        passed += 1
    else:
        print(f"  FAIL  {name}")
        failed += 1


raw_df = pd.DataFrame({
    "age": [63, 67, 41, np.nan], "sex": [1, 1, 0, 1], "cp": [1, 4, 2, 3],
    "trestbps": [145, 999, 130, 120], "chol": [233, 286, 20, 250],
    "fbs": [1, 0, 0, np.nan], "restecg": [2, 2, 0, 0],
    "thalach": [150, 108, 172, 187], "exang": [0, 1, 0, 0],
    "oldpeak": [2.3, 1.5, 1.4, np.nan], "slope": [3, 2, 1, 3],
    "ca": [0, np.nan, 0, 0], "thal": [6, 3, 3, np.nan], "target": [0, 2, 0, 1],
})

print("\n=== data_processing ===")
check("binarize_target collapses >0 to 1", list(binarize_target(pd.Series([0, 1, 2, 3]))) == [0, 1, 1, 1])
result = impute_missing(raw_df)
check("impute_missing removes all NaNs", result.isna().sum().sum() == 0)
result = clip_outliers(raw_df)
check("clip_outliers caps trestbps<=220", result["trestbps"].max() <= 220)
check("clip_outliers floors chol>=100", result["chol"].min() >= 100)
result = clean_and_encode(raw_df)
check("clean_and_encode: target binarized", set(result["target"].unique()).issubset({0, 1}))
check("clean_and_encode: no missing values", result.isna().sum().sum() == 0)
check("clean_and_encode: categorical cols are int", all(pd.api.types.is_integer_dtype(result[c]) for c in CATEGORICAL_COLS))

print("\n=== features ===")
sample_df = pd.DataFrame({
    "age": [63, 45, 58, 50], "trestbps": [145, 130, 120, 140], "chol": [233, 250, 200, 220],
    "thalach": [150, 160, 170, 140], "oldpeak": [2.3, 0.0, 1.4, 0.8], "ca": [0, 1, 2, 0],
    "slope": [3, 1, 2, 2], "sex": [1, 0, 1, 0], "fbs": [1, 0, 0, 0], "exang": [0, 1, 0, 0],
    "cp": [1, 4, 2, 3], "restecg": [2, 0, 0, 1], "thal": [6, 3, 7, 3],
})
X = select_features(sample_df)
check("select_features returns exact column set", list(X.columns) == ALL_FEATURES)
preprocessor = build_preprocessor()
transformed = preprocessor.fit_transform(X)
check("preprocessor output has no NaNs", not np.isnan(transformed).any())
check("preprocessor preserves row count", transformed.shape[0] == len(sample_df))

print("\n=== model ===")
configs = get_model_configs()
check("get_model_configs has 3 models", len(configs) == 3)
check("each config has estimator+param_grid", all("estimator" in c and "param_grid" in c for c in configs.values()))

rng = np.random.RandomState(42)
n = 60
toy = pd.DataFrame({
    "age": rng.randint(30, 75, n), "trestbps": rng.randint(100, 180, n),
    "chol": rng.randint(150, 350, n), "thalach": rng.randint(100, 190, n),
    "oldpeak": rng.uniform(0, 4, n), "ca": rng.randint(0, 4, n),
    "slope": rng.randint(1, 4, n), "sex": rng.randint(0, 2, n),
    "fbs": rng.randint(0, 2, n), "exang": rng.randint(0, 2, n),
    "cp": rng.randint(1, 5, n), "restecg": rng.randint(0, 3, n),
    "thal": rng.choice([3, 6, 7], n),
})
toy["target"] = (toy["thalach"] < toy["thalach"].median()).astype(int)
pipe = build_pipeline(LogisticRegression(max_iter=1000))
pipe.fit(select_features(toy), toy["target"])
preds = pipe.predict(select_features(toy))
acc = (preds == toy["target"]).mean()
check("pipeline fits and predicts binary labels", set(np.unique(preds)).issubset({0, 1}))
check("pipeline beats random chance on separable synthetic data", acc > 0.6)

metrics = evaluate_predictions(
    np.array([0, 1, 1, 0, 1]), np.array([0, 1, 1, 0, 1]), np.array([0.05, 0.95, 0.9, 0.1, 0.85])
)
check("evaluate_predictions perfect case -> all metrics == 1.0", all(v == 1.0 for v in metrics.values()))

print("\n=== predict ===")
one_patient = pd.DataFrame([{
    "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233, "fbs": 1,
    "restecg": 2, "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
}])
result = predict(pipe, one_patient)
check("predict() adds prediction columns", {"predicted_class", "disease_probability", "risk_label"}.issubset(result.columns))
check("predicted probability in [0,1]", 0.0 <= result["disease_probability"].iloc[0] <= 1.0)

try:
    validate_input(one_patient.drop(columns=["age"]))
    check("validate_input raises on missing column", False)
except ValueError as e:
    check("validate_input raises on missing column", "age" in str(e))

print(f"\n{'='*50}\nTOTAL: {passed} passed, {failed} failed\n{'='*50}")
sys.exit(1 if failed else 0)
