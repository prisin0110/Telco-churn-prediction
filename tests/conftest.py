"""
Shared pytest fixtures for all test modules.

WHY FIXTURES?
  Fixtures are pytest's way of providing reusable test setup.
  Instead of creating a sample DataFrame in every test file, we define it
  once here and inject it wherever needed via function parameters.

  Think of fixtures like "test helpers" that are shared across the project.
"""

import os

import numpy as np
import pandas as pd
import pytest
import yaml


@pytest.fixture(scope="session")
def sample_config() -> dict:
    """
    Load the real config from config/config.yaml.

    scope="session" means this is created once per test session (not per test),
    which is efficient since the config doesn't change between tests.
    """
    config_path = os.path.join(os.path.dirname(__file__), "..", "config", "config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """
    Create a minimal 60-row DataFrame mimicking the Telco dataset schema.

    This is used instead of loading real data so tests:
    1. Run fast (no file I/O)
    2. Work even without the dataset downloaded
    3. Are fully deterministic (no dependency on external data)

    We include deliberate edge cases:
    - Some rows with TotalCharges as NaN (tenure=0 edge case)
    - Mixed churn labels for stratification tests
    - Various contract types for feature engineering tests
    """
    np.random.seed(42)
    n = 60

    # Mix of churn/no-churn, various contracts
    churns = (["Yes"] * 16) + (["No"] * 44)  # ~26.7% churn

    data = {
        "customerID": [f"CUST-{i:04d}" for i in range(n)],
        "gender": np.random.choice(["Male", "Female"], n),
        "SeniorCitizen": np.random.choice([0, 1], n, p=[0.84, 0.16]),
        "Partner": np.random.choice(["Yes", "No"], n),
        "Dependents": np.random.choice(["Yes", "No"], n),
        "tenure": np.random.randint(0, 72, n),
        "PhoneService": np.random.choice(["Yes", "No"], n, p=[0.9, 0.1]),
        "MultipleLines": np.random.choice(["Yes", "No", "No phone service"], n),
        "InternetService": np.random.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": np.random.choice(["Yes", "No", "No internet service"], n),
        "OnlineBackup": np.random.choice(["Yes", "No", "No internet service"], n),
        "DeviceProtection": np.random.choice(["Yes", "No", "No internet service"], n),
        "TechSupport": np.random.choice(["Yes", "No", "No internet service"], n),
        "StreamingTV": np.random.choice(["Yes", "No", "No internet service"], n),
        "StreamingMovies": np.random.choice(["Yes", "No", "No internet service"], n),
        "Contract": np.random.choice(
            ["Month-to-month", "One year", "Two year"], n,
            p=[0.55, 0.24, 0.21]
        ),
        "PaperlessBilling": np.random.choice(["Yes", "No"], n),
        "PaymentMethod": np.random.choice(
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"], n
        ),
        "MonthlyCharges": np.random.uniform(18, 119, n).round(2),
        "TotalCharges": np.where(
            np.random.randint(0, 72, n) == 0,
            np.nan,  # simulate new customers with no TotalCharges
            np.random.uniform(18, 8000, n).round(2)
        ),
        "Churn": churns,
    }

    # Fix TotalCharges to be object type like real CSV (space for nulls)
    df = pd.DataFrame(data)
    # Ensure a few rows have tenure=0 with TotalCharges as NaN
    df.loc[0, "tenure"] = 0
    df.loc[0, "TotalCharges"] = np.nan
    df.loc[1, "tenure"] = 0
    df.loc[1, "TotalCharges"] = np.nan

    # Fix a known edge case: is_new_customer threshold test
    df.loc[5, "tenure"] = 6
    df.loc[6, "tenure"] = 7

    # Ensure num_services test: one row with all services "Yes"
    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    for col in service_cols:
        df.loc[10, col] = "Yes"

    # Ensure Contract test
    df.loc[20, "Contract"] = "Month-to-month"
    df.loc[21, "Contract"] = "One year"

    return df


@pytest.fixture
def clean_df(sample_raw_df, sample_config):
    """
    Return a cleaned DataFrame (after DataPreprocessor.clean()).
    """
    from src.data.preprocessing import DataPreprocessor
    preprocessor = DataPreprocessor(sample_config)
    return preprocessor.clean(sample_raw_df)


@pytest.fixture
def split_data(clean_df, sample_config):
    """
    Return (X_train, X_test, y_train, y_test) from the cleaned fixture data.
    """
    from src.data.preprocessing import DataPreprocessor
    preprocessor = DataPreprocessor(sample_config)
    return preprocessor.split(clean_df)


@pytest.fixture
def feature_engineered_data(split_data, sample_config):
    """
    Return (X_train_eng, X_test_eng, y_train, y_test) after feature engineering.
    """
    from src.features.build_features import FeatureEngineer
    X_train, X_test, y_train, y_test = split_data
    engineer = FeatureEngineer(sample_config)
    X_train_eng = engineer.transform(X_train)
    X_test_eng = engineer.transform(X_test)
    return X_train_eng, X_test_eng, y_train, y_test


@pytest.fixture
def transformed_data(feature_engineered_data, sample_config):
    """
    Return (X_train_t, X_test_t, y_train, y_test, pipeline_builder) after
    fitting the ColumnTransformer pipeline.
    """
    from src.features.build_features import FeaturePipelineBuilder
    X_train_eng, X_test_eng, y_train, y_test = feature_engineered_data
    builder = FeaturePipelineBuilder(sample_config)
    X_train_t = builder.fit_transform(X_train_eng, y_train)
    X_test_t = builder.transform(X_test_eng)
    return X_train_t, X_test_t, y_train, y_test, builder
