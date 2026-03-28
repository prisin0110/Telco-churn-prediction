"""
Prediction module — the bridge between trained models and the outside world.

WHY A SEPARATE PREDICTOR CLASS?
  The FastAPI endpoint and Streamlit app both need to make predictions.
  Instead of duplicating the inference logic in two places, we put it here.
  Both apps just import ChurnPredictor — one source of truth.

INFERENCE PIPELINE (must match training exactly):
  raw input dict -> DataFrame -> FeatureEngineer.transform() ->
  FeaturePipelineBuilder.transform() -> model.predict_proba() -> probability

RISK LEVELS:
  < 0.3: Low — customer is stable
  0.3–0.6: Medium — worth monitoring
  > 0.6: High — immediate intervention recommended
"""

import os

import joblib
import numpy as np
import pandas as pd
import yaml
from loguru import logger

from src.features.build_features import FeatureEngineer, FeaturePipelineBuilder


class ChurnPredictor:
    """
    Loads the trained model + preprocessor and performs inference.

    Handles the complete inference pipeline:
    raw customer data -> feature engineering -> preprocessing -> prediction

    Used by:
    - app/main.py (FastAPI)
    - app/streamlit_app.py (Streamlit UI)
    """

    RISK_THRESHOLDS = {
        "Low": (0.0, 0.3),
        "Medium": (0.3, 0.6),
        "High": (0.6, 1.0),
    }

    REQUIRED_INPUT_COLUMNS = [
        "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
        "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
        "MonthlyCharges", "TotalCharges"
    ]

    def __init__(self, config: dict):
        self.config = config
        self.model = None
        self.pipeline_builder = None
        self.feature_engineer = None
        self._is_loaded = False
        self._model_type = None

    def load(
        self,
        model_path: str = None,
        preprocessor_path: str = None
    ) -> None:
        """
        Load the trained model and fitted preprocessor from disk.

        Args:
            model_path: Path to the best_model.joblib file
            preprocessor_path: Path to the preprocessor.joblib file
        """
        model_path = model_path or self.config["api"]["model_path"]
        preprocessor_path = preprocessor_path or self.config["api"]["preprocessor_path"]

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at '{model_path}'. "
                f"Run: python src/models/train.py"
            )
        if not os.path.exists(preprocessor_path):
            raise FileNotFoundError(
                f"Preprocessor not found at '{preprocessor_path}'. "
                f"Run: python src/models/train.py"
            )

        self.model = joblib.load(model_path)
        self._model_type = type(self.model).__name__

        self.pipeline_builder = FeaturePipelineBuilder(self.config)
        self.pipeline_builder.load(preprocessor_path)

        self.feature_engineer = FeatureEngineer(self.config)

        self._is_loaded = True
        logger.info(f"Model loaded: {self._model_type} from {model_path}")

    def _check_loaded(self) -> None:
        """Raise RuntimeError if model isn't loaded yet."""
        if not self._is_loaded:
            raise RuntimeError(
                "Model not loaded. Call ChurnPredictor.load() first."
            )

    def _validate_and_convert_input(
        self, input_data: dict | list[dict]
    ) -> pd.DataFrame:
        """
        Convert input (dict or list of dicts) to a validated DataFrame.

        Checks that all required columns are present.

        Args:
            input_data: Single customer dict or list of dicts

        Returns:
            DataFrame with one or more rows

        Raises:
            ValueError: If required columns are missing
        """
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        elif isinstance(input_data, list):
            df = pd.DataFrame(input_data)
        else:
            raise TypeError(f"Expected dict or list of dicts, got {type(input_data)}")

        missing_cols = set(self.REQUIRED_INPUT_COLUMNS) - set(df.columns)
        if missing_cols:
            raise ValueError(
                f"Missing required input columns: {sorted(missing_cols)}"
            )

        return df

    def predict_proba(
        self, input_data: dict | list[dict]
    ) -> np.ndarray:
        """
        Full inference pipeline: raw input -> churn probability.

        Args:
            input_data: Single customer dict or list of dicts

        Returns:
            1D numpy array of churn probabilities (one per customer)
        """
        self._check_loaded()

        df = self._validate_and_convert_input(input_data)

        # Apply feature engineering (stateless)
        df_eng = self.feature_engineer.transform(df)

        # Apply fitted preprocessor (stateful — uses fitted scaler/encoders)
        X = self.pipeline_builder.transform(df_eng)

        # Get probability for class 1 (churn)
        probabilities = self.model.predict_proba(X)[:, 1]
        return probabilities

    def predict(
        self,
        input_data: dict | list[dict],
        threshold: float = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Predict churn class labels and probabilities.

        Args:
            input_data: Single customer dict or list of dicts
            threshold: Decision threshold (default from config)

        Returns:
            (predictions, probabilities) — both 1D numpy arrays
        """
        threshold = threshold or self.config["evaluation"]["threshold"]
        probabilities = self.predict_proba(input_data)
        predictions = (probabilities >= threshold).astype(int)
        return predictions, probabilities

    def predict_single(
        self,
        customer_data: dict,
        threshold: float = None
    ) -> dict:
        """
        Predict churn for a single customer and return a structured result.

        This is the primary method called by the FastAPI endpoint.

        Args:
            customer_data: Dict with all required customer features
            threshold: Decision threshold (default from config)

        Returns:
            Dict with prediction details:
            {
                "churn_probability": float,
                "churn_prediction": bool,
                "risk_level": "Low" | "Medium" | "High",
                "confidence": float  (distance from threshold)
            }
        """
        threshold = threshold or self.config["evaluation"]["threshold"]
        probabilities = self.predict_proba(customer_data)
        churn_prob = float(probabilities[0])

        risk_level = self._get_risk_level(churn_prob)

        return {
            "churn_probability": round(churn_prob, 4),
            "churn_prediction": churn_prob >= threshold,
            "risk_level": risk_level,
            "confidence": round(abs(churn_prob - threshold), 4),
        }

    def predict_batch(
        self,
        customers: list[dict],
        threshold: float = None
    ) -> list[dict]:
        """
        Predict churn for a batch of customers.

        More efficient than calling predict_single in a loop because the
        preprocessing pipeline runs once on the full batch.

        Args:
            customers: List of customer feature dicts
            threshold: Decision threshold

        Returns:
            List of prediction dicts (same format as predict_single)
        """
        threshold = threshold or self.config["evaluation"]["threshold"]
        probabilities = self.predict_proba(customers)

        results = []
        for prob in probabilities:
            churn_prob = float(prob)
            results.append({
                "churn_probability": round(churn_prob, 4),
                "churn_prediction": churn_prob >= threshold,
                "risk_level": self._get_risk_level(churn_prob),
                "confidence": round(abs(churn_prob - threshold), 4),
            })
        return results

    def _get_risk_level(self, probability: float) -> str:
        """Map churn probability to a human-readable risk level."""
        if probability < 0.3:
            return "Low"
        elif probability < 0.6:
            return "Medium"
        else:
            return "High"

    def get_model_info(self) -> dict:
        """
        Return metadata about the loaded model.

        Used by the FastAPI /model-info endpoint.
        """
        feature_count = 0
        if self.pipeline_builder and self.pipeline_builder.feature_names_out:
            feature_count = len(self.pipeline_builder.feature_names_out)

        return {
            "model_type": self._model_type or "Not loaded",
            "model_path": self.config["api"]["model_path"],
            "is_loaded": self._is_loaded,
            "feature_count": feature_count,
            "threshold": self.config["evaluation"]["threshold"],
        }
