"""
Task 1b: Data Cleaning & Preprocessing
========================================
- Loads the raw multi-site UCI Heart Disease data
- Handles missing values ('?' -> NaN -> imputed)
- Encodes the multi-class target into a binary label
- Produces a model-ready cleaned CSV
"""

import os
import pandas as pd
import numpy as np

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]

SOURCE_FILES = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va": "processed.va.data",
}

# Features that are naturally categorical (encoded as integers in the raw data)
CATEGORICAL_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]


def load_raw(use_all_sites: bool = False) -> pd.DataFrame:
    """Load either the clean Cleveland-only set or all 4 combined sites."""
    frames = []
    sites = SOURCE_FILES if use_all_sites else {"cleveland": SOURCE_FILES["cleveland"]}
    for source, fname in sites.items():
        path = os.path.join(RAW_DIR, fname)
        df = pd.read_csv(path, header=None, names=COLUMN_NAMES, na_values="?")
        df["source"] = source
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def clean_and_encode(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Binary target: 0 = no disease, 1-4 (any presence) -> 1
    df["target"] = (df["target"] > 0).astype(int)

    # 2. Handle missing values
    #    Numeric columns -> median imputation
    for col in NUMERIC_COLS:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    #    Categorical columns -> mode imputation
    for col in CATEGORICAL_COLS:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    # 3. Ensure correct dtypes after imputation
    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype(int)

    # 4. Basic sanity-check clipping (guards against data-entry outliers)
    df["trestbps"] = df["trestbps"].clip(lower=80, upper=220)
    df["chol"] = df["chol"].clip(lower=100, upper=600)
    df["thalach"] = df["thalach"].clip(lower=60, upper=220)

    return df


def report_missing(df: pd.DataFrame, label: str):
    missing = df.isna().sum()
    missing = missing[missing > 0]
    print(f"\nMissing values in {label} BEFORE cleaning:")
    print(missing if len(missing) else "None")


if __name__ == "__main__":
    # ---- Cleveland-only (primary dataset: cleanest, 303 records) ----
    cleveland_raw = load_raw(use_all_sites=False)
    report_missing(cleveland_raw, "Cleveland")
    cleveland_clean = clean_and_encode(cleveland_raw)
    cleveland_clean.to_csv(os.path.join(OUT_DIR, "heart_disease_clean.csv"), index=False)
    print(f"\nSaved cleaned Cleveland dataset: {cleveland_clean.shape}")
    print(cleveland_clean.isna().sum().sum(), "missing values remaining")

    # ---- All 4 sites combined (larger dataset, more missingness) ----
    all_raw = load_raw(use_all_sites=True)
    report_missing(all_raw, "Combined (4 sites)")
    all_clean = clean_and_encode(all_raw)
    all_clean.to_csv(os.path.join(OUT_DIR, "heart_disease_clean_combined.csv"), index=False)
    print(f"\nSaved cleaned combined dataset: {all_clean.shape}")
    print(all_clean.isna().sum().sum(), "missing values remaining")
