"""
tests/test_data_processing.py
================================
Unit tests for heart_disease.data_processing
"""

import numpy as np
import pandas as pd
import pytest

from heart_disease.data_processing import (
    binarize_target,
    impute_missing,
    clip_outliers,
    clean_and_encode,
    CATEGORICAL_COLS,
    NUMERIC_COLS,
)


@pytest.fixture
def raw_df():
    """A small synthetic frame mimicking the raw UCI schema, including
    missing values ('?' already converted to NaN) and out-of-range outliers.
    """
    return pd.DataFrame({
        "age": [63, 67, 41, np.nan],
        "sex": [1, 1, 0, 1],
        "cp": [1, 4, 2, 3],
        "trestbps": [145, 999, 130, 120],   # 999 is an implausible outlier
        "chol": [233, 286, 20, 250],        # 20 is an implausible outlier
        "fbs": [1, 0, 0, np.nan],
        "restecg": [2, 2, 0, 0],
        "thalach": [150, 108, 172, 187],
        "exang": [0, 1, 0, 0],
        "oldpeak": [2.3, 1.5, 1.4, np.nan],
        "slope": [3, 2, 1, 3],
        "ca": [0, np.nan, 0, 0],
        "thal": [6, 3, 3, np.nan],
        "target": [0, 2, 0, 1],
    })


class TestBinarizeTarget:
    def test_zero_stays_zero(self):
        assert binarize_target(pd.Series([0])).iloc[0] == 0

    def test_any_positive_becomes_one(self):
        result = binarize_target(pd.Series([1, 2, 3, 4]))
        assert (result == 1).all()

    def test_mixed_series(self):
        result = binarize_target(pd.Series([0, 1, 0, 3, 2]))
        assert list(result) == [0, 1, 0, 1, 1]

    def test_output_is_integer_dtype(self):
        result = binarize_target(pd.Series([0, 1, 2]))
        assert result.dtype == int


class TestImputeMissing:
    def test_no_missing_values_remain(self, raw_df):
        result = impute_missing(raw_df)
        for col in NUMERIC_COLS + CATEGORICAL_COLS:
            assert result[col].isna().sum() == 0, f"{col} still has missing values"

    def test_numeric_imputed_with_median(self, raw_df):
        expected_median = raw_df["age"].median()
        result = impute_missing(raw_df)
        # the row that was NaN should now equal the column median
        assert result.loc[3, "age"] == expected_median

    def test_categorical_imputed_with_mode(self, raw_df):
        result = impute_missing(raw_df)
        expected_mode = raw_df["fbs"].mode()[0]
        assert result.loc[3, "fbs"] == expected_mode

    def test_does_not_mutate_input(self, raw_df):
        original_na_count = raw_df["age"].isna().sum()
        impute_missing(raw_df)
        assert raw_df["age"].isna().sum() == original_na_count  # input unchanged

    def test_no_missing_data_is_a_noop(self):
        df = pd.DataFrame({"age": [50, 60], "sex": [0, 1]})
        result = impute_missing(df)
        pd.testing.assert_frame_equal(result, df)


class TestClipOutliers:
    def test_high_outlier_clipped(self, raw_df):
        result = clip_outliers(raw_df)
        assert result["trestbps"].max() <= 220

    def test_low_outlier_clipped(self, raw_df):
        result = clip_outliers(raw_df)
        assert result["chol"].min() >= 100

    def test_in_range_values_unchanged(self):
        df = pd.DataFrame({"trestbps": [120, 140], "chol": [200, 250], "thalach": [150, 160]})
        result = clip_outliers(df)
        pd.testing.assert_frame_equal(result, df)


class TestCleanAndEncode:
    def test_target_is_binarized(self, raw_df):
        result = clean_and_encode(raw_df)
        assert set(result["target"].unique()).issubset({0, 1})

    def test_no_missing_values_after_cleaning(self, raw_df):
        result = clean_and_encode(raw_df)
        assert result.isna().sum().sum() == 0

    def test_categorical_columns_are_integer_typed(self, raw_df):
        result = clean_and_encode(raw_df)
        for col in CATEGORICAL_COLS:
            assert pd.api.types.is_integer_dtype(result[col]), f"{col} is not integer-typed"

    def test_row_count_preserved(self, raw_df):
        result = clean_and_encode(raw_df)
        assert len(result) == len(raw_df)

    def test_outliers_clipped_within_cleaning(self, raw_df):
        result = clean_and_encode(raw_df)
        assert result["trestbps"].max() <= 220
        assert result["chol"].min() >= 100
