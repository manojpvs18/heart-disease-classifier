"""
heart_disease.features
=========================
Importable feature-engineering / preprocessing-pipeline construction.
(Refactored from scripts/04_feature_engineering.py.)
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca", "slope"]
BINARY_FEATURES = ["sex", "fbs", "exang"]
NOMINAL_FEATURES = ["cp", "restecg", "thal"]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + NOMINAL_FEATURES
TARGET = "target"


def build_preprocessor() -> ColumnTransformer:
    """ColumnTransformer: scale numeric, one-hot nominal, pass through binary."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
            ("nom", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), NOMINAL_FEATURES),
        ],
        remainder="drop",
    )


def select_features(df):
    """Return only the columns the model expects, in the expected order."""
    return df[ALL_FEATURES]
