"""
predict.py
============
Loads the packaged model (preprocessing + classifier bundled in a single
scikit-learn Pipeline) and runs inference on new patient records.

This is the canonical way to reuse the model — the SAME fitted
preprocessing transformers (StandardScaler, OneHotEncoder) that were used
during training are applied automatically, since they are serialized
inside the pipeline. There is no separate manual preprocessing step to
forget or get wrong.

Usage:
    python predict.py                      # runs on the built-in example patient
    python predict.py --csv new_patients.csv --out predictions.csv
"""

import os
import argparse
import joblib
import pandas as pd

MODEL_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.joblib")

# Exact raw feature order / names / types the pipeline expects.
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "slope"]
BINARY_FEATURES = ["sex", "fbs", "exang"]
NOMINAL_FEATURES = ["cp", "restecg", "thal"]
REQUIRED_COLUMNS = NUMERIC_FEATURES + BINARY_FEATURES + NOMINAL_FEATURES

# One fully worked example patient (fields match the UCI schema exactly)
EXAMPLE_PATIENT = {
    "age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233,
    "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
    "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
}


def load_model(path=MODEL_PATH):
    """Load the full pipeline: preprocessing transformers + classifier."""
    model = joblib.load(path)
    return model


def validate_input(df: pd.DataFrame):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df[REQUIRED_COLUMNS]


def predict(model, df: pd.DataFrame) -> pd.DataFrame:
    df = validate_input(df)
    proba = model.predict_proba(df)[:, 1]
    pred = model.predict(df)
    result = df.copy()
    result["predicted_class"] = pred
    result["disease_probability"] = proba.round(4)
    result["risk_label"] = pd.cut(
        proba, bins=[-0.01, 0.33, 0.66, 1.01],
        labels=["Low", "Moderate", "High"]
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Heart disease risk prediction")
    parser.add_argument("--csv", type=str, default=None,
                         help="Path to a CSV of patients with the required columns")
    parser.add_argument("--out", type=str, default=None,
                         help="Path to save predictions CSV (optional)")
    args = parser.parse_args()

    model = load_model()
    print(f"Loaded model: {type(model.named_steps['clf']).__name__}")
    print(f"Pipeline steps: {list(model.named_steps.keys())}\n")

    if args.csv:
        input_df = pd.read_csv(args.csv)
    else:
        print("No --csv provided; running on the built-in example patient.\n")
        input_df = pd.DataFrame([EXAMPLE_PATIENT])

    results = predict(model, input_df)
    print(results.to_string(index=False))

    if args.out:
        results.to_csv(args.out, index=False)
        print(f"\nSaved predictions -> {args.out}")
