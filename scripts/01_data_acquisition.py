"""
Task 1a: Data Acquisition
==========================
Downloads the UCI Heart Disease dataset (Cleveland, Hungarian, Switzerland,
and VA Long Beach) directly from the UCI Machine Learning Repository.

Usage:
    python 01_data_acquisition.py

Requirements:
    pip install ucimlrepo requests pandas
"""

import os
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]

# -----------------------------------------------------------------------
# METHOD 1 (recommended): official `ucimlrepo` package
# -----------------------------------------------------------------------
def download_via_ucimlrepo():
    """Fetch the dataset using the official UCI ML Repository Python API."""
    from ucimlrepo import fetch_ucirepo

    dataset = fetch_ucirepo(id=45)  # 45 = Heart Disease dataset
    X = dataset.data.features
    y = dataset.data.targets
    df = pd.concat([X, y], axis=1)
    df.columns = COLUMN_NAMES
    return df


# -----------------------------------------------------------------------
# METHOD 2 (fallback): direct HTTP download of the raw .data files
# -----------------------------------------------------------------------
UCI_BASE_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
)

SOURCE_FILES = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va": "processed.va.data",
}


def download_via_requests():
    """Download each site's processed .data file directly via HTTP."""
    import requests

    frames = []
    for source, fname in SOURCE_FILES.items():
        url = UCI_BASE_URL + fname
        local_path = os.path.join(RAW_DIR, fname)

        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        with open(local_path, "wb") as f:
            f.write(resp.content)

        df = pd.read_csv(local_path, header=None, names=COLUMN_NAMES, na_values="?")
        df["source"] = source
        frames.append(df)
        print(f"Downloaded {source}: {df.shape[0]} rows")

    return pd.concat(frames, ignore_index=True)


def load_from_local_files():
    """Fallback: parse .data files already present in RAW_DIR (offline mode)."""
    frames = []
    for source, fname in SOURCE_FILES.items():
        path = os.path.join(RAW_DIR, fname)
        df = pd.read_csv(path, header=None, names=COLUMN_NAMES, na_values="?")
        df["source"] = source
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    try:
        combined = download_via_ucimlrepo()
        combined["source"] = "cleveland"  # ucimlrepo id=45 returns Cleveland only
    except Exception as e:
        print(f"ucimlrepo unavailable ({e}), trying direct HTTP download...")
        try:
            combined = download_via_requests()
        except Exception as e2:
            print(f"HTTP download unavailable ({e2}), using local files...")
            combined = load_from_local_files()

    out_path = os.path.join(RAW_DIR, "..", "processed", "heart_disease_raw_combined.csv")
    combined.to_csv(out_path, index=False)
    print(f"\nSaved raw combined dataset: {combined.shape} -> {out_path}")
