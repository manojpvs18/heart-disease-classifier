"""
heart_disease.data_processing
================================
Importable, testable data cleaning & preprocessing functions.
(Refactored from scripts/02_preprocessing.py so the logic can be unit tested.)
"""

import pandas as pd

CATEGORICAL_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]

# Physiologically plausible bounds used to clip data-entry outliers
CLIP_BOUNDS = {
    "trestbps": (80, 220),
    "chol": (100, 600),
    "thalach": (60, 220),
}


def binarize_target(series: pd.Series) -> pd.Series:
    """Collapse the original 0-4 severity scale into a binary label.
    0 -> 0 (no disease), any of 1/2/3/4 -> 1 (disease present).
    """
    return (series > 0).astype(int)


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Median-impute numeric columns, mode-impute categorical columns.
    Returns a new DataFrame; does not mutate the input.
    """
    df = df.copy()
    for col in NUMERIC_COLS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_COLS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode()[0])
    return df


def clip_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Clip a few numeric columns to physiologically plausible ranges."""
    df = df.copy()
    for col, (lo, hi) in CLIP_BOUNDS.items():
        if col in df.columns:
            df[col] = df[col].clip(lower=lo, upper=hi)
    return df


def clean_and_encode(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning pipeline: binarize target, impute missing values,
    clip outliers, and cast categorical columns to int.
    """
    df = df.copy()

    if "target" in df.columns:
        df["target"] = binarize_target(df["target"])

    df = impute_missing(df)
    df = clip_outliers(df)

    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].astype(int)

    return df


def load_raw_file(path: str, source_name: str = "cleveland") -> pd.DataFrame:
    """Load a single raw UCI .data file (comma-separated, '?' = missing)."""
    df = pd.read_csv(path, header=None, names=COLUMN_NAMES, na_values="?")
    df["source"] = source_name
    return df
