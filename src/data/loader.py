"""
Data loading module for Telco Customer Churn dataset.

WHY A SEPARATE LOADER?
  The loader's only job is to get data from disk into a DataFrame with
  correct types. It does NOT clean, encode, or transform anything.
  Keeping loading separate from preprocessing makes each step testable
  and replaceable independently.
"""

import json
import os

import pandas as pd
import yaml
from loguru import logger


class SchemaValidationError(Exception):
    """Raised when the loaded DataFrame is missing expected columns."""
    pass


class RawDataLoader:
    """
    Loads the raw Telco Customer Churn CSV into a pandas DataFrame.

    Responsibilities:
    - Load CSV from disk
    - Fix the known TotalCharges dtype issue (it's object in the raw file)
    - Validate that all expected columns are present
    - Provide basic dataset statistics for logging/reporting

    Does NOT: clean, encode, scale, or split data.
    """

    EXPECTED_COLUMNS = [
        "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
        "tenure", "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
        "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"
    ]

    def __init__(self, config: dict):
        self.config = config

    def load(self, file_path: str) -> pd.DataFrame:
        """
        Load the raw CSV with minimal type fixes.

        The key fix here is TotalCharges: in the raw dataset, customers with
        tenure=0 (brand new customers) have a whitespace string " " instead of
        a number. pandas reads it as object/string. We convert it to float,
        which turns the whitespace into NaN — handled later in preprocessing.

        Args:
            file_path: Path to the raw CSV file

        Returns:
            DataFrame with all original columns, TotalCharges as float64

        Raises:
            FileNotFoundError: If the CSV doesn't exist
            SchemaValidationError: If expected columns are missing
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"Dataset not found at '{file_path}'. "
                f"Run: python src/data/download.py"
            )

        logger.info(f"Loading raw data from: {file_path}")
        df = pd.read_csv(file_path)

        # Fix TotalCharges: object -> float (whitespace becomes NaN)
        # WHY: The raw file has " " (space) for new customers with tenure=0
        # who haven't been billed yet. pd.to_numeric handles this gracefully.
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

        self.validate_schema(df)
        logger.info(f"Loaded {len(df)} rows x {len(df.columns)} columns")
        return df

    def validate_schema(self, df: pd.DataFrame) -> None:
        """
        Verify all 21 expected columns are present.

        Raises:
            SchemaValidationError: With a list of missing columns
        """
        missing = set(self.EXPECTED_COLUMNS) - set(df.columns)
        if missing:
            raise SchemaValidationError(
                f"Missing columns in dataset: {sorted(missing)}"
            )

    def get_basic_info(self, df: pd.DataFrame) -> dict:
        """
        Return a summary dict useful for logging and README stats.

        Returns dict with shape, null counts, target distribution,
        and memory usage.
        """
        target_col = self.config["data"]["target_column"]
        target_dist = df[target_col].value_counts().to_dict()
        churn_rate = (
            df[target_col].value_counts(normalize=True).get("Yes", 0) * 100
        )

        info = {
            "rows": len(df),
            "columns": len(df.columns),
            "null_counts": df.isnull().sum()[df.isnull().sum() > 0].to_dict(),
            "target_distribution": target_dist,
            "churn_rate_pct": round(churn_rate, 2),
            "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 3),
            "dtypes": df.dtypes.astype(str).to_dict(),
        }

        logger.info(
            f"Dataset summary: {info['rows']} rows, "
            f"churn rate: {info['churn_rate_pct']}%, "
            f"nulls: {info['null_counts']}"
        )
        return info


def load_processed_split(
    split: str,
    processed_dir: str,
    target_column: str = "Churn"
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load a preprocessed train or test split from CSV.

    Args:
        split: "train" or "test"
        processed_dir: Directory containing train.csv and test.csv
        target_column: Name of the target column

    Returns:
        (X, y) tuple — features DataFrame and target Series
    """
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got '{split}'")

    path = os.path.join(processed_dir, f"{split}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Processed {split} split not found at '{path}'. "
            f"Run the preprocessing pipeline first."
        )

    df = pd.read_csv(path)
    X = df.drop(columns=[target_column])
    y = df[target_column]

    logger.info(f"Loaded {split} split: {X.shape[0]} rows x {X.shape[1]} features")
    return X, y


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load and return the YAML config file as a dict."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)
