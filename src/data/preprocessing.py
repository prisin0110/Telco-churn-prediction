"""
Data preprocessing module for Telco Customer Churn dataset.

WHY PREPROCESSING IS SEPARATE FROM LOADING:
  Loading = get data from disk
  Preprocessing = make data ML-ready (clean, encode target, split)
  Feature engineering = create new features (build_features.py)

  This clear separation means you can swap any step without touching others.
  It also makes unit testing much easier.

WHAT THIS MODULE DOES:
  1. Drops the customer ID (not a feature, just an identifier)
  2. Handles the 11 rows with missing TotalCharges (impute with median)
  3. Encodes target: "Yes"/"No" -> 1/0
  4. Performs stratified train/test split
  5. Saves processed splits to disk

WHAT IT DOES NOT DO:
  - Scale numeric features (that's in FeaturePipelineBuilder)
  - One-hot encode categoricals (that's in FeaturePipelineBuilder)
  - Create engineered features (that's in FeatureEngineer)
"""

import json
import os

import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split

from src.data.loader import RawDataLoader, load_config


class DataPreprocessor:
    """
    Transforms raw DataFrame into clean, split-ready DataFrames.

    This is a stateless transformer — no fitting happens here.
    All fitting (scalers, encoders) happens in FeaturePipelineBuilder.
    """

    def __init__(self, config: dict):
        self.config = config
        self.target_col = config["data"]["target_column"]
        self.id_col = config["data"]["id_column"]

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply minimal, safe cleaning to the raw DataFrame.

        Steps:
        1. Drop customerID — it's just a unique identifier, not a feature.
           Including it would cause the model to memorize customers, not patterns.

        2. Strip whitespace from all string columns — prevents mismatches
           like "Yes " != "Yes"

        3. Handle TotalCharges NaN (11 rows where tenure=0) — these customers
           haven't been billed yet. Imputing with median is reasonable here
           since 11 rows out of 7043 (<0.2%) won't affect the model.

        4. Encode target: "Yes"/"No" -> 1/0
           sklearn expects numeric targets for classification.

        Args:
            df: Raw DataFrame from RawDataLoader.load()

        Returns:
            Cleaned DataFrame (target encoded, ID dropped, no nulls)
        """
        df = df.copy()

        # Step 1: Drop customer ID
        if self.id_col in df.columns:
            df = df.drop(columns=[self.id_col])
            logger.debug(f"Dropped '{self.id_col}' column")

        # Step 2: Strip whitespace from string columns
        str_cols = df.select_dtypes(include="object").columns
        for col in str_cols:
            df[col] = df[col].str.strip()

        # Step 3: Impute TotalCharges NaN with median
        # WHY MEDIAN not MEAN: median is robust to outliers (extreme TotalCharges
        # for long-tenure customers could skew the mean)
        n_nulls = df["TotalCharges"].isnull().sum()
        if n_nulls > 0:
            median_val = df["TotalCharges"].median()
            df["TotalCharges"] = df["TotalCharges"].fillna(median_val)
            logger.info(f"Imputed {n_nulls} TotalCharges NaN values with median ({median_val:.2f})")

        # Step 4: Encode target variable
        if df[self.target_col].dtype == "object":
            df[self.target_col] = df[self.target_col].map({"Yes": 1, "No": 0})
            logger.debug(f"Encoded target '{self.target_col}': Yes->1, No->0")

        # Validate: no nulls remaining
        remaining_nulls = df.isnull().sum().sum()
        if remaining_nulls > 0:
            logger.warning(f"Still {remaining_nulls} null values after cleaning!")
        else:
            logger.info("Cleaning complete: 0 null values remaining")

        return df

    def split(
        self,
        df: pd.DataFrame,
        test_size: float = None,
        random_state: int = None
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Perform a stratified train/test split.

        WHY STRATIFIED?
          Our dataset has ~26.5% churn. If we split randomly, by chance we
          might get 30% churn in train and 20% in test — that's data leakage
          of distribution. Stratified split preserves the 26.5% ratio in
          BOTH train and test.

        Args:
            df: Cleaned DataFrame with target column
            test_size: Fraction for test set (default from config)
            random_state: Seed for reproducibility (default from config)

        Returns:
            (X_train, X_test, y_train, y_test)
        """
        test_size = test_size or self.config["data"]["test_size"]
        random_state = random_state or self.config["data"]["random_state"]

        X = df.drop(columns=[self.target_col])
        y = df[self.target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y  # preserve class distribution in both splits
        )

        # Log class distribution to verify stratification worked
        train_churn_rate = y_train.mean() * 100
        test_churn_rate = y_test.mean() * 100
        logger.info(
            f"Split complete: train={len(X_train)} rows ({train_churn_rate:.1f}% churn), "
            f"test={len(X_test)} rows ({test_churn_rate:.1f}% churn)"
        )

        return X_train, X_test, y_train, y_test

    def save_splits(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        output_dir: str
    ) -> None:
        """
        Save train/test splits and feature names to disk.

        Saves:
        - data/processed/train.csv
        - data/processed/test.csv
        - data/processed/feature_names.json

        WHY SAVE FEATURE NAMES?
          Later, the API needs to know what columns are expected as input.
          Saving them here avoids hardcoding column names in multiple places.
        """
        os.makedirs(output_dir, exist_ok=True)

        # Concatenate X + y before saving (easier to reload)
        train_df = X_train.copy()
        train_df[self.target_col] = y_train.values

        test_df = X_test.copy()
        test_df[self.target_col] = y_test.values

        train_path = os.path.join(output_dir, "train.csv")
        test_path = os.path.join(output_dir, "test.csv")
        features_path = os.path.join(output_dir, "feature_names.json")

        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)

        feature_names = X_train.columns.tolist()
        with open(features_path, "w") as f:
            json.dump({"features": feature_names}, f, indent=2)

        logger.info(f"Saved train split ({len(train_df)} rows) -> {train_path}")
        logger.info(f"Saved test split ({len(test_df)} rows) -> {test_path}")
        logger.info(f"Saved {len(feature_names)} feature names -> {features_path}")

    def run_pipeline(
        self,
        raw_path: str,
        output_dir: str
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Convenience method: run the full preprocessing pipeline end-to-end.

        Steps: load -> clean -> split -> save

        Returns:
            (X_train, X_test, y_train, y_test)
        """
        loader = RawDataLoader(self.config)
        df_raw = loader.load(raw_path)

        df_clean = self.clean(df_raw)
        X_train, X_test, y_train, y_test = self.split(df_clean)
        self.save_splits(X_train, X_test, y_train, y_test, output_dir)

        return X_train, X_test, y_train, y_test


def main():
    """Run the preprocessing pipeline from the command line."""
    import sys
    logger.remove()
    logger.add(sys.stdout, format="{time:HH:mm:ss} | {level} | {message}", level="INFO")

    config = load_config("config/config.yaml")
    preprocessor = DataPreprocessor(config)
    preprocessor.run_pipeline(
        raw_path=config["data"]["raw_path"],
        output_dir=config["data"]["processed_dir"]
    )
    logger.success("Preprocessing complete.")


if __name__ == "__main__":
    main()
