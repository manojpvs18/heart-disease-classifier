"""
Task 2a: Feature Engineering
==============================
Prepares final ML-ready features from the cleaned dataset:
- Splits data into train/test sets (stratified)
- Builds a ColumnTransformer pipeline: StandardScaler for numeric features,
  OneHotEncoder for nominal categorical features, passthrough for binaries
- Saves the fitted preprocessing pipeline for reuse in training + deployment
"""

import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Feature groups (based on EDA findings from Task 1)
# ---------------------------------------------------------------------------
# Continuous / ordinal numeric features -> scale
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "slope"]

# Already-binary features -> pass through unchanged (no encoding needed)
BINARY_FEATURES = ["sex", "fbs", "exang"]

# Nominal categorical features with >2 unlabelled categories -> one-hot encode
NOMINAL_FEATURES = ["cp", "restecg", "thal"]

TARGET = "target"


def build_preprocessor():
    """ColumnTransformer: scale numeric, one-hot nominal, pass through binary."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
            ("nom", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), NOMINAL_FEATURES),
        ],
        remainder="drop",
    )


def load_and_split(test_size=0.2, random_state=42):
    df = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "heart_disease_clean.csv"))
    df = df.drop(columns=["source"], errors="ignore")

    X = df[NUMERIC_FEATURES + BINARY_FEATURES + NOMINAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split()

    print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
    print(f"Train class balance:\n{y_train.value_counts(normalize=True).round(3)}")
    print(f"Test class balance:\n{y_test.value_counts(normalize=True).round(3)}")

    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)

    # Report resulting feature names after transformation
    feature_names = preprocessor.get_feature_names_out()
    print(f"\nTotal engineered features: {len(feature_names)}")
    print(list(feature_names))

    # Persist raw splits + fitted preprocessor for the training script
    joblib.dump(preprocessor, os.path.join(MODEL_DIR, "preprocessor.joblib"))
    X_train.to_csv(os.path.join(BASE_DIR, "data", "processed", "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(BASE_DIR, "data", "processed", "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(BASE_DIR, "data", "processed", "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(BASE_DIR, "data", "processed", "y_test.csv"), index=False)

    print("\nSaved preprocessor + train/test splits.")
