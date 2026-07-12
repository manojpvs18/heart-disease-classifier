"""
tests/test_features.py
=========================
Unit tests for heart_disease.features
"""

import numpy as np
import pandas as pd
import pytest

from heart_disease.features import (
    build_preprocessor,
    select_features,
    ALL_FEATURES,
    NUMERIC_FEATURES,
    NOMINAL_FEATURES,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "age": [63, 45, 58, 50],
        "trestbps": [145, 130, 120, 140],
        "chol": [233, 250, 200, 220],
        "thalach": [150, 160, 170, 140],
        "oldpeak": [2.3, 0.0, 1.4, 0.8],
        "ca": [0, 1, 2, 0],
        "slope": [3, 1, 2, 2],
        "sex": [1, 0, 1, 0],
        "fbs": [1, 0, 0, 0],
        "exang": [0, 1, 0, 0],
        "cp": [1, 4, 2, 3],
        "restecg": [2, 0, 0, 1],
        "thal": [6, 3, 7, 3],
        "target": [1, 0, 1, 0],
        "extra_col_not_used": [1, 2, 3, 4],
    })


class TestSelectFeatures:
    def test_returns_only_expected_columns(self, sample_df):
        result = select_features(sample_df)
        assert list(result.columns) == ALL_FEATURES

    def test_drops_extra_columns(self, sample_df):
        result = select_features(sample_df)
        assert "extra_col_not_used" not in result.columns
        assert "target" not in result.columns


class TestBuildPreprocessor:
    def test_fits_without_error(self, sample_df):
        preprocessor = build_preprocessor()
        X = select_features(sample_df)
        preprocessor.fit(X)  # should not raise

    def test_transform_produces_no_nans(self, sample_df):
        preprocessor = build_preprocessor()
        X = select_features(sample_df)
        transformed = preprocessor.fit_transform(X)
        assert not np.isnan(transformed).any()

    def test_transform_row_count_preserved(self, sample_df):
        preprocessor = build_preprocessor()
        X = select_features(sample_df)
        transformed = preprocessor.fit_transform(X)
        assert transformed.shape[0] == len(sample_df)

    def test_numeric_features_are_scaled(self, sample_df):
        preprocessor = build_preprocessor()
        X = select_features(sample_df)
        transformed = preprocessor.fit_transform(X)
        # scaled numeric block should have ~zero mean
        numeric_block = transformed[:, :len(NUMERIC_FEATURES)]
        assert np.allclose(numeric_block.mean(axis=0), 0, atol=1e-8)

    def test_output_feature_names_include_one_hot_categories(self, sample_df):
        preprocessor = build_preprocessor()
        X = select_features(sample_df)
        preprocessor.fit(X)
        feature_names = preprocessor.get_feature_names_out()
        # at least one one-hot column should exist per nominal feature
        for col in NOMINAL_FEATURES:
            assert any(col in name for name in feature_names)

    def test_unknown_category_at_transform_time_does_not_crash(self, sample_df):
        preprocessor = build_preprocessor()
        X = select_features(sample_df)
        preprocessor.fit(X)

        X_new = X.copy()
        X_new.loc[0, "thal"] = 999  # category never seen during fit
        transformed = preprocessor.transform(X_new)  # should not raise
        assert transformed.shape[0] == len(X_new)
