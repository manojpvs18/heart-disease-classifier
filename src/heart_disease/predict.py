"""
heart_disease.predict
========================
Importable inference helpers.
(Refactored from model_package/model/predict.py.)
"""

import pandas as pd

from heart_disease.features import ALL_FEATURES


def validate_input(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all required columns are present; return them in canonical order.
    Raises ValueError listing any missing columns.
    """
    missing = [c for c in ALL_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df[ALL_FEATURES]


def predict(model, df: pd.DataFrame) -> pd.DataFrame:
    """Run the full pipeline (preprocessing + classifier) on raw patient rows
    and return the input augmented with prediction columns.
    """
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
