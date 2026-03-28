"""
Feature engineering and sklearn pipeline construction.

WHY FEATURE ENGINEERING MATTERS (interview answer):
  Raw data rarely tells the full story. We create new features that
  capture domain knowledge — things a business analyst would know.

  For example, 'is_new_customer' captures the insight that customers
  in their first 6 months have the highest churn risk. The model
  COULD learn this from 'tenure' alone, but giving it a binary flag
  makes this pattern immediately obvious and easier to learn.

TWO-STAGE APPROACH:
  1. FeatureEngineer (this file, first half):
     - Adds computed columns to the DataFrame
     - STATELESS: no fitting required, safe to apply to train AND test

  2. FeaturePipelineBuilder (this file, second half):
     - Builds a sklearn ColumnTransformer
     - STATEFUL: fit ONLY on training data, then transform both splits
     - Handles scaling, encoding, etc.

CRITICAL RULE (Data Leakage Prevention):
  FeaturePipelineBuilder MUST be fit on training data only.
  Never fit on the full dataset before splitting — this leaks
  test set statistics (like mean/variance) into training.
"""

import json
import os
import re

import numpy as np
import pandas as pd
import joblib
from loguru import logger
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ─────────────────────────────────────────────
# Part 1: Feature Engineer (stateless)
# ─────────────────────────────────────────────

class FeatureEngineer:
    """
    Adds domain-knowledge-driven engineered features to the DataFrame.

    All methods are STATELESS — they compute new columns from existing ones
    without storing any parameters. This means you can safely call .transform()
    on both train and test sets without risk of data leakage.

    Engineered features (7 total):
    ┌─────────────────────────┬──────────────────────────────────────┬─────────────────────────────┐
    │ Feature                 │ Logic                                │ Why it helps                │
    ├─────────────────────────┼──────────────────────────────────────┼─────────────────────────────┤
    │ tenure_group            │ pd.cut into 6 bins                   │ Non-linear tenure effect    │
    │ num_services            │ Count of active add-on services      │ Service stickiness proxy    │
    │ is_new_customer         │ tenure <= 6                          │ First 6mo = highest risk    │
    │ charges_per_tenure      │ MonthlyCharges / (tenure + 1)        │ Normalised spend            │
    │ has_security_tech       │ OnlineSecurity OR TechSupport == Yes │ Engagement proxy            │
    │ monthly_to_total_ratio  │ MonthlyCharges / (TotalCharges + 1)  │ Detects recent price hikes  │
    │ is_month_to_month       │ Contract == 'Month-to-month'         │ Strongest single predictor  │
    └─────────────────────────┴──────────────────────────────────────┴─────────────────────────────┘
    """

    def __init__(self, config: dict):
        self.config = config
        self.bins = config["features"]["engineered"]["tenure_bins"]
        self.labels = config["features"]["engineered"]["tenure_labels"]
        self.new_customer_threshold = config["features"]["engineered"]["new_customer_threshold"]

    def add_tenure_group(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Bin tenure into 6-month groups.

        WHY: The relationship between tenure and churn is not linear.
        Customers who just joined (0-12 months) churn at a very different
        rate than 5-year customers. Binning captures these thresholds.
        """
        df = df.copy()
        df["tenure_group"] = pd.cut(
            df["tenure"],
            bins=self.bins,
            labels=self.labels,
            right=True,
            include_lowest=True
        ).astype(str)
        return df

    def add_num_services(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Count how many add-on services the customer has subscribed to.

        WHY: Customers with more services have more switching costs —
        they'd lose everything if they left. This is a classic
        'stickiness' metric in telecoms. More services = lower churn.

        Counts only 'Yes' values across 8 service columns.
        'No phone service' and 'No internet service' count as 0.
        """
        df = df.copy()
        service_cols = [
            "PhoneService", "MultipleLines", "OnlineSecurity",
            "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies"
        ]
        # Map: 'Yes' -> 1, anything else -> 0, then sum across columns
        df["num_services"] = df[service_cols].apply(
            lambda col: (col == "Yes").astype(int)
        ).sum(axis=1)
        return df

    def add_is_new_customer(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Flag customers in their first N months (default: 6).

        WHY: EDA consistently shows that customers who churn often do so
        within the first 6 months — they signed up expecting something
        different, or competitors offered a better deal. This binary
        flag makes that pattern explicit for the model.
        """
        df = df.copy()
        df["is_new_customer"] = (df["tenure"] <= self.new_customer_threshold).astype(int)
        return df

    def add_charges_per_tenure(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalise MonthlyCharges by tenure: MonthlyCharges / (tenure + 1).

        WHY: Two customers paying $80/month are not equivalent if one has
        been with us 1 month and another for 5 years. Normalising gives
        a 'price per month of loyalty' signal. The +1 prevents division by zero.
        """
        df = df.copy()
        df["charges_per_tenure"] = df["MonthlyCharges"] / (df["tenure"] + 1)
        return df

    def add_has_security_tech(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Flag customers with OnlineSecurity OR TechSupport active.

        WHY: These services indicate deeper engagement with the platform
        and signal that the customer trusts and relies on the company.
        EDA shows these customers churn significantly less.
        """
        df = df.copy()
        df["has_security_tech"] = (
            (df["OnlineSecurity"] == "Yes") | (df["TechSupport"] == "Yes")
        ).astype(int)
        return df

    def add_monthly_to_total_ratio(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Ratio of MonthlyCharges to TotalCharges: MonthlyCharges / (TotalCharges + 1).

        WHY: If this ratio is high, the customer's recent monthly charge is
        close to their total spend — meaning they're either new OR their price
        was recently increased significantly. Both are churn risk signals.
        The +1 prevents division by zero for new customers.
        """
        df = df.copy()
        df["monthly_to_total_ratio"] = df["MonthlyCharges"] / (df["TotalCharges"] + 1)
        return df

    def add_is_month_to_month(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Binary flag: is the customer on a month-to-month contract?

        WHY: This is typically the #1 most predictive feature in churn models.
        Month-to-month customers have zero switching cost — they can leave
        with no penalty. EDA shows ~88% of churners are on month-to-month.
        """
        df = df.copy()
        df["is_month_to_month"] = (df["Contract"] == "Month-to-month").astype(int)
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering steps in sequence.

        This is the only method you need to call externally.
        It calls all add_* methods in order and returns the enriched DataFrame.

        Args:
            df: Cleaned DataFrame (from DataPreprocessor.clean())

        Returns:
            DataFrame with original columns + 7 new engineered columns
        """
        logger.info(f"Feature engineering: starting with {len(df.columns)} columns")
        df = self.add_tenure_group(df)
        df = self.add_num_services(df)
        df = self.add_is_new_customer(df)
        df = self.add_charges_per_tenure(df)
        df = self.add_has_security_tech(df)
        df = self.add_monthly_to_total_ratio(df)
        df = self.add_is_month_to_month(df)
        logger.info(f"Feature engineering: finished with {len(df.columns)} columns (+7 engineered)")
        return df


# ─────────────────────────────────────────────
# Part 2: Feature Pipeline Builder (stateful)
# ─────────────────────────────────────────────

class FeaturePipelineBuilder:
    """
    Builds and fits a sklearn ColumnTransformer pipeline.

    WHY sklearn PIPELINE?
      Using sklearn's Pipeline and ColumnTransformer ensures that the EXACT
      same transformations applied during training are applied during inference.
      This eliminates a whole class of bugs where training and inference
      preprocessing diverge.

    HOW COLUMN TRANSFORMER WORKS:
      It applies different transformations to different column groups:
      - Numerical columns: impute missing + standardize (mean=0, std=1)
      - Binary columns: pass through as-is (already 0/1)
      - Categorical columns: one-hot encode

      All transformations are fit ONLY on training data (no leakage).

    NOTE ON SCALING + TREE MODELS:
      StandardScaler doesn't help Random Forest or XGBoost (tree models
      are scale-invariant), but it doesn't hurt them either. Using the
      same pipeline for all models keeps the code simple and consistent.
    """

    def __init__(self, config: dict):
        self.config = config
        self.preprocessor = None   # fitted ColumnTransformer
        self.feature_names_out = None

    def _get_binary_service_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode Yes/No service columns to 1/0 before ColumnTransformer.

        WHY BEFORE ColumnTransformer?
          The binary Yes/No columns have 3 possible values:
          'Yes', 'No', 'No phone service', 'No internet service'
          We collapse all non-'Yes' to 0. This is easier to do here
          than inside a Pipeline step.
        """
        df = df.copy()
        binary_cols = self.config["features"]["binary_cols"]

        for col in binary_cols:
            if col in df.columns:
                if df[col].dtype == object:
                    df[col] = (df[col] == "Yes").astype(int)
        return df

    def _encode_gender(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode gender: Female -> 0, Male -> 1.
        We use label encoding for gender (binary) rather than OHE to
        avoid adding an extra column.
        """
        df = df.copy()
        if "gender" in df.columns and df["gender"].dtype == object:
            df["gender"] = (df["gender"] == "Male").astype(int)
        return df

    def build(self, df: pd.DataFrame) -> ColumnTransformer:
        """
        Build the unfitted ColumnTransformer based on actual columns in df.

        This is called internally by fit_transform().
        """
        cfg = self.config["features"]

        # Determine which columns are actually present in df
        numerical_cols = [c for c in cfg["numerical_cols"] if c in df.columns]
        binary_cols = [c for c in cfg["binary_cols"] if c in df.columns and c != "Churn"]
        categorical_cols = [
            c for c in cfg["categorical_ohe_cols"]
            if c in df.columns and c != "gender"  # gender handled separately
        ]

        # Numerical pipeline: impute (safety net) + scale
        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        # Categorical pipeline: OHE with unknown handling
        # drop='first' reduces multicollinearity for Logistic Regression
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(
                handle_unknown="ignore",
                drop="first",
                sparse_output=False
            )),
        ])

        transformer = ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, numerical_cols),
                ("cat", categorical_pipeline, categorical_cols),
                ("passthrough", "passthrough", binary_cols),
            ],
            remainder="drop",
            verbose_feature_names_out=True
        )

        logger.debug(
            f"Pipeline built: {len(numerical_cols)} numerical, "
            f"{len(categorical_cols)} categorical OHE, "
            f"{len(binary_cols)} binary passthrough"
        )
        return transformer

    def fit_transform(self, X: pd.DataFrame, y: pd.Series = None) -> np.ndarray:
        """
        Pre-process X, build pipeline, fit on X, and return transformed array.

        IMPORTANT: Call this ONLY on training data.

        Steps:
        1. Encode binary Yes/No columns to 1/0
        2. Encode gender to 0/1
        3. Build ColumnTransformer
        4. Fit on training data
        5. Transform and return numpy array

        Args:
            X: Feature DataFrame (training set, without target column)
            y: Target Series (not used, but kept for sklearn API compatibility)

        Returns:
            Transformed numpy array
        """
        X = self._get_binary_service_cols(X)
        X = self._encode_gender(X)

        self.preprocessor = self.build(X)
        X_transformed = self.preprocessor.fit_transform(X)

        self.feature_names_out = self._get_clean_feature_names()
        logger.info(
            f"Pipeline fitted: {X_transformed.shape[1]} features after transformation "
            f"(from {X.shape[1]} input columns)"
        )
        return X_transformed

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Apply the FITTED pipeline to new data (test set or API input).

        IMPORTANT: Must call fit_transform() before calling this.

        Args:
            X: Feature DataFrame (test set or single prediction)

        Returns:
            Transformed numpy array with same number of columns as training output
        """
        if self.preprocessor is None:
            raise RuntimeError("Pipeline not fitted. Call fit_transform() first.")

        X = self._get_binary_service_cols(X)
        X = self._encode_gender(X)
        return self.preprocessor.transform(X)

    def _get_clean_feature_names(self) -> list[str]:
        """
        Extract and clean feature names from the fitted ColumnTransformer.

        sklearn's get_feature_names_out() returns names like:
        'num__tenure', 'cat__Contract_One year', 'passthrough__SeniorCitizen'
        We strip the prefix to get cleaner names for plots and reports.
        """
        try:
            raw_names = self.preprocessor.get_feature_names_out()
            # Remove the transformer prefix (e.g., 'num__tenure' -> 'tenure')
            clean_names = [re.sub(r"^(num|cat|passthrough)__", "", name) for name in raw_names]
            return clean_names
        except Exception as e:
            logger.warning(f"Could not extract feature names: {e}")
            return []

    def get_feature_names(self) -> list[str]:
        """Return the list of feature names after transformation."""
        if self.feature_names_out is None:
            raise RuntimeError("Pipeline not fitted. Call fit_transform() first.")
        return self.feature_names_out

    def save(self, path: str) -> None:
        """
        Serialize the fitted pipeline to disk using joblib.

        WHY JOBLIB (not pickle)?
          joblib is optimized for numpy arrays and sklearn objects — faster
          and more memory-efficient than standard pickle for ML artifacts.
        """
        if self.preprocessor is None:
            raise RuntimeError("Cannot save: pipeline not fitted.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(
            {"preprocessor": self.preprocessor, "feature_names": self.feature_names_out},
            path
        )
        logger.info(f"Pipeline saved -> {path}")

    def load(self, path: str) -> None:
        """Load a previously fitted pipeline from disk."""
        data = joblib.load(path)
        self.preprocessor = data["preprocessor"]
        self.feature_names_out = data["feature_names"]
        logger.info(f"Pipeline loaded from {path}")
