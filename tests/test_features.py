"""
Unit tests for src/features/build_features.py

KEY THINGS WE'RE TESTING:
  1. Engineered feature values are correct (math/logic)
  2. Edge cases don't cause errors (tenure=0, all services Yes, etc.)
  3. No data leakage: FeatureEngineer is stateless
  4. Pipeline produces consistent output shapes between train and test
"""

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import FeatureEngineer, FeaturePipelineBuilder


class TestFeatureEngineer:

    def test_tenure_group_bins_correctly(self, sample_raw_df, sample_config):
        """Customer with tenure=6 should be in '0-12' group."""
        engineer = FeatureEngineer(sample_config)
        df = engineer.add_tenure_group(sample_raw_df.copy())
        # Get a row with tenure=6
        row = df[df["tenure"] == 6]
        if len(row) > 0:
            assert row.iloc[0]["tenure_group"] == "0-12"

    def test_tenure_group_column_exists(self, sample_raw_df, sample_config):
        """tenure_group column should be present after transform."""
        engineer = FeatureEngineer(sample_config)
        result = engineer.transform(sample_raw_df.copy())
        assert "tenure_group" in result.columns

    def test_num_services_all_yes(self, sample_config):
        """
        A customer with all 8 services set to 'Yes' should have num_services=8.
        """
        row = pd.DataFrame([{
            "PhoneService": "Yes", "MultipleLines": "Yes",
            "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
            "DeviceProtection": "Yes", "TechSupport": "Yes",
            "StreamingTV": "Yes", "StreamingMovies": "Yes",
            "tenure": 12, "MonthlyCharges": 90.0, "TotalCharges": 1080.0,
            "Contract": "One year",
        }])
        engineer = FeatureEngineer(sample_config)
        result = engineer.add_num_services(row)
        assert result.iloc[0]["num_services"] == 8

    def test_num_services_none(self, sample_config):
        """
        A customer with all services 'No' or 'No internet service' should have
        num_services=0.
        """
        row = pd.DataFrame([{
            "PhoneService": "No", "MultipleLines": "No phone service",
            "OnlineSecurity": "No internet service", "OnlineBackup": "No internet service",
            "DeviceProtection": "No internet service", "TechSupport": "No internet service",
            "StreamingTV": "No internet service", "StreamingMovies": "No internet service",
            "tenure": 5, "MonthlyCharges": 20.0, "TotalCharges": 100.0,
            "Contract": "Month-to-month",
        }])
        engineer = FeatureEngineer(sample_config)
        result = engineer.add_num_services(row)
        assert result.iloc[0]["num_services"] == 0

    def test_is_new_customer_threshold_boundary(self, sample_config):
        """
        tenure=6 -> is_new_customer=1 (at threshold)
        tenure=7 -> is_new_customer=0 (above threshold)
        """
        df = pd.DataFrame([
            {"tenure": 6},
            {"tenure": 7},
        ])
        engineer = FeatureEngineer(sample_config)
        result = engineer.add_is_new_customer(df)
        assert result.iloc[0]["is_new_customer"] == 1, "tenure=6 should be new customer"
        assert result.iloc[1]["is_new_customer"] == 0, "tenure=7 should NOT be new customer"

    def test_charges_per_tenure_no_division_by_zero(self, sample_config):
        """tenure=0 should not produce inf or NaN (we add +1 to denominator)."""
        df = pd.DataFrame([{"tenure": 0, "MonthlyCharges": 50.0}])
        engineer = FeatureEngineer(sample_config)
        result = engineer.add_charges_per_tenure(df)
        val = result.iloc[0]["charges_per_tenure"]
        assert not np.isnan(val), "charges_per_tenure should not be NaN for tenure=0"
        assert not np.isinf(val), "charges_per_tenure should not be inf for tenure=0"

    def test_has_security_tech_with_online_security(self, sample_config):
        """has_security_tech should be 1 if OnlineSecurity is 'Yes'."""
        df = pd.DataFrame([
            {"OnlineSecurity": "Yes", "TechSupport": "No"},
            {"OnlineSecurity": "No", "TechSupport": "No"},
        ])
        engineer = FeatureEngineer(sample_config)
        result = engineer.add_has_security_tech(df)
        assert result.iloc[0]["has_security_tech"] == 1
        assert result.iloc[1]["has_security_tech"] == 0

    def test_is_month_to_month_encoding(self, sample_config):
        """
        Contract='Month-to-month' -> is_month_to_month=1
        Contract='Two year' -> is_month_to_month=0
        """
        df = pd.DataFrame([
            {"Contract": "Month-to-month"},
            {"Contract": "One year"},
            {"Contract": "Two year"},
        ])
        engineer = FeatureEngineer(sample_config)
        result = engineer.add_is_month_to_month(df)
        assert result.iloc[0]["is_month_to_month"] == 1
        assert result.iloc[1]["is_month_to_month"] == 0
        assert result.iloc[2]["is_month_to_month"] == 0

    def test_transform_adds_all_engineered_columns(self, sample_raw_df, sample_config):
        """All 7 engineered columns should be present after .transform()."""
        expected_cols = {
            "tenure_group", "num_services", "is_new_customer",
            "charges_per_tenure", "has_security_tech",
            "monthly_to_total_ratio", "is_month_to_month"
        }
        engineer = FeatureEngineer(sample_config)
        result = engineer.transform(sample_raw_df.copy())
        for col in expected_cols:
            assert col in result.columns, f"Expected column '{col}' not found after transform()"

    def test_transform_preserves_original_row_count(self, sample_raw_df, sample_config):
        """transform() should not add or remove rows."""
        engineer = FeatureEngineer(sample_config)
        result = engineer.transform(sample_raw_df.copy())
        assert len(result) == len(sample_raw_df)

    def test_no_data_leakage_stateless(self, sample_raw_df, sample_config):
        """
        FeatureEngineer should have no internal state after transform().
        Calling transform() twice on different data should give independent results.
        This verifies there's no leakage between train and test transforms.
        """
        engineer = FeatureEngineer(sample_config)
        result1 = engineer.transform(sample_raw_df.copy())
        result2 = engineer.transform(sample_raw_df.iloc[:10].copy())
        # The first 10 rows of result1 should equal result2
        assert len(result2) == 10
        pd.testing.assert_frame_equal(
            result1.iloc[:10][["num_services", "is_new_customer"]].reset_index(drop=True),
            result2[["num_services", "is_new_customer"]].reset_index(drop=True)
        )


class TestFeaturePipelineBuilder:

    def test_fit_transform_returns_numpy_array(self, feature_engineered_data, sample_config):
        """fit_transform() output must be a numpy array (sklearn expects this)."""
        X_train, _, y_train, _ = feature_engineered_data
        builder = FeaturePipelineBuilder(sample_config)
        result = builder.fit_transform(X_train, y_train)
        assert isinstance(result, np.ndarray), "fit_transform should return np.ndarray"

    def test_train_and_test_have_same_columns(self, feature_engineered_data, sample_config):
        """
        X_train and X_test must have the same number of columns after transformation.
        Mismatch here would crash model training/inference.
        """
        X_train, X_test, y_train, _ = feature_engineered_data
        builder = FeaturePipelineBuilder(sample_config)
        X_train_t = builder.fit_transform(X_train, y_train)
        X_test_t = builder.transform(X_test)
        assert X_train_t.shape[1] == X_test_t.shape[1], (
            f"Train has {X_train_t.shape[1]} columns, "
            f"test has {X_test_t.shape[1]} columns — mismatch!"
        )

    def test_feature_names_match_output_shape(self, feature_engineered_data, sample_config):
        """
        Number of feature names must match number of output columns.
        Mismatch would cause wrong labels in feature importance plots.
        """
        X_train, _, y_train, _ = feature_engineered_data
        builder = FeaturePipelineBuilder(sample_config)
        X_transformed = builder.fit_transform(X_train, y_train)
        feature_names = builder.get_feature_names()
        assert len(feature_names) == X_transformed.shape[1], (
            f"Feature names count ({len(feature_names)}) != "
            f"transformed columns ({X_transformed.shape[1]})"
        )

    def test_transform_raises_if_not_fitted(self, feature_engineered_data, sample_config):
        """
        Calling transform() before fit_transform() should raise RuntimeError.
        This prevents silent wrong predictions when the pipeline isn't loaded.
        """
        X_train, _, _, _ = feature_engineered_data
        builder = FeaturePipelineBuilder(sample_config)
        with pytest.raises(RuntimeError, match="fit_transform"):
            builder.transform(X_train)

    def test_no_nan_in_transformed_output(self, feature_engineered_data, sample_config):
        """
        The pipeline includes a SimpleImputer so NaN values should be gone
        after transformation.
        """
        X_train, X_test, y_train, _ = feature_engineered_data
        builder = FeaturePipelineBuilder(sample_config)
        X_train_t = builder.fit_transform(X_train, y_train)
        X_test_t = builder.transform(X_test)
        assert not np.isnan(X_train_t).any(), "NaN values in transformed train set"
        assert not np.isnan(X_test_t).any(), "NaN values in transformed test set"

    def test_save_and_load_pipeline(self, feature_engineered_data, sample_config, tmp_path):
        """
        Saving and loading the pipeline should produce identical transformations.
        This verifies that inference (loading) matches training.
        """
        X_train, X_test, y_train, _ = feature_engineered_data
        builder = FeaturePipelineBuilder(sample_config)
        X_train_t = builder.fit_transform(X_train, y_train)

        save_path = str(tmp_path / "preprocessor.joblib")
        builder.save(save_path)

        builder2 = FeaturePipelineBuilder(sample_config)
        builder2.load(save_path)

        X_test_t_original = builder.transform(X_test)
        X_test_t_loaded = builder2.transform(X_test)

        np.testing.assert_array_almost_equal(
            X_test_t_original, X_test_t_loaded,
            err_msg="Loaded pipeline produces different results than original"
        )
