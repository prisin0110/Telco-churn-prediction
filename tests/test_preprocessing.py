"""
Unit tests for src/data/preprocessing.py

WHY TEST PREPROCESSING?
  Preprocessing bugs are silent killers. If your target encoding is wrong,
  your model trains fine but predicts backwards. If your split isn't stratified,
  your CV scores are misleading. These tests catch that.

  Rule of thumb: test every transformation that changes data values,
  not just the ones that seem risky.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.loader import SchemaValidationError, RawDataLoader
from src.data.preprocessing import DataPreprocessor


class TestDataPreprocessor:

    def test_clean_drops_customer_id(self, sample_raw_df, sample_config):
        """customerID should be removed after clean() — it's an identifier, not a feature."""
        preprocessor = DataPreprocessor(sample_config)
        result = preprocessor.clean(sample_raw_df)
        assert "customerID" not in result.columns

    def test_clean_encodes_target_to_binary(self, sample_raw_df, sample_config):
        """
        Churn 'Yes'/'No' must become 1/0 integers.
        If this mapping were reversed (Yes=0, No=1), our model would
        predict the wrong class — a critical bug.
        """
        preprocessor = DataPreprocessor(sample_config)
        result = preprocessor.clean(sample_raw_df)
        churn_col = result[sample_config["data"]["target_column"]]
        assert set(churn_col.unique()).issubset({0, 1}), "Churn should be 0 or 1 only"
        assert churn_col.dtype in [int, np.int64, np.int32]

    def test_clean_yes_maps_to_1(self, sample_config):
        """
        Verify direction of mapping: Yes -> 1, No -> 0 (not reversed).
        """
        df = pd.DataFrame({
            "customerID": ["A", "B"],
            "gender": ["Male", "Female"],
            "SeniorCitizen": [0, 1],
            "Partner": ["Yes", "No"],
            "Dependents": ["No", "No"],
            "tenure": [12, 24],
            "PhoneService": ["Yes", "Yes"],
            "MultipleLines": ["No", "No"],
            "InternetService": ["DSL", "Fiber optic"],
            "OnlineSecurity": ["Yes", "No"],
            "OnlineBackup": ["No", "No"],
            "DeviceProtection": ["No", "No"],
            "TechSupport": ["No", "No"],
            "StreamingTV": ["No", "Yes"],
            "StreamingMovies": ["No", "No"],
            "Contract": ["Month-to-month", "One year"],
            "PaperlessBilling": ["Yes", "No"],
            "PaymentMethod": ["Electronic check", "Mailed check"],
            "MonthlyCharges": [50.0, 75.0],
            "TotalCharges": [600.0, 1800.0],
            "Churn": ["Yes", "No"],
        })
        preprocessor = DataPreprocessor(sample_config)
        result = preprocessor.clean(df)
        assert result.iloc[0]["Churn"] == 1, "Churn='Yes' should map to 1"
        assert result.iloc[1]["Churn"] == 0, "Churn='No' should map to 0"

    def test_clean_handles_total_charges_nan(self, sample_raw_df, sample_config):
        """
        Rows with TotalCharges=NaN (tenure=0 customers) should have
        numeric values after cleaning (imputed with median).
        """
        preprocessor = DataPreprocessor(sample_config)
        result = preprocessor.clean(sample_raw_df)
        assert result["TotalCharges"].isnull().sum() == 0, \
            "TotalCharges should have no NaN values after imputation"
        assert result["TotalCharges"].dtype in [float, np.float64], \
            "TotalCharges should be float after conversion"

    def test_clean_no_nulls_after_cleaning(self, sample_raw_df, sample_config):
        """After clean(), the DataFrame should have zero null values."""
        preprocessor = DataPreprocessor(sample_config)
        result = preprocessor.clean(sample_raw_df)
        total_nulls = result.isnull().sum().sum()
        assert total_nulls == 0, f"Expected 0 nulls after cleaning, found {total_nulls}"

    def test_split_returns_four_objects(self, clean_df, sample_config):
        """split() should return a 4-tuple: (X_train, X_test, y_train, y_test)."""
        preprocessor = DataPreprocessor(sample_config)
        result = preprocessor.split(clean_df)
        assert len(result) == 4

    def test_split_row_counts_sum_to_total(self, clean_df, sample_config):
        """X_train rows + X_test rows should equal total rows in cleaned DataFrame."""
        preprocessor = DataPreprocessor(sample_config)
        X_train, X_test, y_train, y_test = preprocessor.split(clean_df)
        total_rows = len(clean_df)
        assert len(X_train) + len(X_test) == total_rows

    def test_split_no_target_in_X(self, clean_df, sample_config):
        """The target column should NOT be in X_train or X_test."""
        preprocessor = DataPreprocessor(sample_config)
        X_train, X_test, y_train, y_test = preprocessor.split(clean_df)
        target = sample_config["data"]["target_column"]
        assert target not in X_train.columns
        assert target not in X_test.columns

    def test_split_is_stratified(self, clean_df, sample_config):
        """
        Churn rate in train and test should be within 5% of each other.
        This verifies stratification is working (we pass stratify=y).
        """
        preprocessor = DataPreprocessor(sample_config)
        X_train, X_test, y_train, y_test = preprocessor.split(clean_df)
        train_rate = y_train.mean()
        test_rate = y_test.mean()
        assert abs(train_rate - test_rate) < 0.05, \
            f"Churn rates diverged: train={train_rate:.3f}, test={test_rate:.3f}"

    def test_split_y_contains_only_binary(self, clean_df, sample_config):
        """y_train and y_test should contain only 0s and 1s."""
        preprocessor = DataPreprocessor(sample_config)
        _, _, y_train, y_test = preprocessor.split(clean_df)
        assert set(y_train.unique()).issubset({0, 1})
        assert set(y_test.unique()).issubset({0, 1})

    def test_save_and_reload_splits(self, split_data, sample_config, tmp_path):
        """
        Saving then loading a split should produce identical data.
        Tests that save_splits + load_processed_split are inverse operations.
        """
        from src.data.loader import load_processed_split
        X_train, X_test, y_train, y_test = split_data
        preprocessor = DataPreprocessor(sample_config)
        preprocessor.save_splits(X_train, X_test, y_train, y_test, str(tmp_path))

        target = sample_config["data"]["target_column"]
        X_train_loaded, y_train_loaded = load_processed_split("train", str(tmp_path), target)
        assert X_train_loaded.shape == X_train.shape
        assert len(y_train_loaded) == len(y_train)


class TestRawDataLoader:

    def test_schema_validation_raises_on_missing_column(self, sample_config):
        """
        If a required column is missing, SchemaValidationError should be raised.
        This prevents silent downstream failures.
        """
        df = pd.DataFrame({"customerID": ["A"], "gender": ["Male"]})
        loader = RawDataLoader(sample_config)
        with pytest.raises(SchemaValidationError):
            loader.validate_schema(df)

    def test_schema_validation_passes_with_correct_columns(self, sample_raw_df, sample_config):
        """No error should be raised when all 21 columns are present."""
        loader = RawDataLoader(sample_config)
        loader.validate_schema(sample_raw_df)  # should not raise

    def test_load_raises_if_file_not_found(self, sample_config):
        """FileNotFoundError should be raised with a helpful message."""
        loader = RawDataLoader(sample_config)
        with pytest.raises(FileNotFoundError, match="download.py"):
            loader.load("data/raw/nonexistent_file.csv")
