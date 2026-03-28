"""
Unit tests for src/models/train.py and src/models/predict.py.

WHAT WE TEST:
  ModelTrainer:
  - Single model training returns a fitted GridSearchCV
  - CV score is in a valid range [0, 1]
  - Models are saved correctly as .joblib files
  - Best model selection returns a valid name

  ChurnPredictor:
  - Predictions have the correct output format
  - Probabilities are in [0, 1]
  - Risk level logic is correct
  - Batch predictions work
  - Missing fields raise ValueError
  - Model-not-loaded raises RuntimeError

NOTE: We use fast hyperparameter grids in tests to keep them quick.
Real training with full grids happens via src/models/train.py.
"""

import os

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression


class TestModelTrainer:

    def test_train_single_model_returns_grid_search(
        self, transformed_data, sample_config
    ):
        """train_single_model returns a fitted GridSearchCV."""
        from sklearn.model_selection import GridSearchCV
        from src.models.train import ModelTrainer

        X_train, _, y_train, _, _ = transformed_data
        trainer = ModelTrainer(sample_config)
        model = LogisticRegression(max_iter=200, random_state=42, class_weight="balanced")
        # Use tiny grid for speed
        param_grid = {"C": [0.1, 1.0]}
        result = trainer.train_single_model("test_lr", model, param_grid, X_train, y_train)
        assert isinstance(result, GridSearchCV)
        assert hasattr(result, "best_estimator_")
        assert hasattr(result, "best_score_")

    def test_cv_score_in_valid_range(self, transformed_data, sample_config):
        """CV AUC score must be between 0 and 1."""
        from src.models.train import ModelTrainer

        X_train, _, y_train, _, _ = transformed_data
        trainer = ModelTrainer(sample_config)
        model = LogisticRegression(max_iter=200, random_state=42, class_weight="balanced")
        result = trainer.train_single_model("test_lr", model, {"C": [1.0]}, X_train, y_train)
        assert 0.0 <= result.best_score_ <= 1.0, \
            f"CV AUC out of range: {result.best_score_}"

    def test_save_creates_joblib_files(self, transformed_data, sample_config, tmp_path):
        """After save_all_models, .joblib files should exist at output_dir."""
        from src.models.train import ModelTrainer

        X_train, _, y_train, _, _ = transformed_data
        trainer = ModelTrainer(sample_config)
        model = LogisticRegression(max_iter=200, random_state=42, class_weight="balanced")
        trainer.models["test_lr"] = trainer.train_single_model(
            "test_lr", model, {"C": [1.0]}, X_train, y_train
        )
        trainer.cv_scores["test_lr"] = trainer.models["test_lr"].best_score_
        trainer.best_model_name = "test_lr"

        trainer.save_all_models(str(tmp_path))

        assert os.path.exists(tmp_path / "test_lr.joblib"), "Model file should exist"
        assert os.path.exists(tmp_path / "best_model.joblib"), "Best model file should exist"
        assert os.path.exists(tmp_path / "model_registry.json"), "Registry should exist"

    def test_select_best_model_returns_valid_name(self, transformed_data, sample_config):
        """Best model name must be one of the trained model names."""
        from src.models.train import ModelTrainer

        X_train, _, y_train, _, _ = transformed_data
        trainer = ModelTrainer(sample_config)
        model = LogisticRegression(max_iter=200, random_state=42, class_weight="balanced")
        trainer.models["lr"] = trainer.train_single_model(
            "lr", model, {"C": [1.0]}, X_train, y_train
        )
        trainer.cv_scores["lr"] = trainer.models["lr"].best_score_

        best = trainer.select_best_model()
        assert best in trainer.models


class TestChurnPredictor:
    """
    Tests for ChurnPredictor. Since these require a loaded model,
    we train a minimal LR model as part of the fixture.
    """

    @pytest.fixture
    def minimal_predictor(self, transformed_data, sample_config, tmp_path):
        """
        Create a ChurnPredictor with a minimal trained model for testing.
        """
        from src.models.train import ModelTrainer
        from src.models.predict import ChurnPredictor

        X_train, _, y_train, _, builder = transformed_data

        # Train a minimal model
        trainer = ModelTrainer(sample_config)
        model = LogisticRegression(max_iter=200, random_state=42, class_weight="balanced")
        trainer.models["logistic_regression"] = trainer.train_single_model(
            "logistic_regression", model, {"C": [1.0]}, X_train, y_train
        )
        trainer.cv_scores["logistic_regression"] = (
            trainer.models["logistic_regression"].best_score_
        )
        trainer.best_model_name = "logistic_regression"

        model_path = str(tmp_path / "best_model.joblib")
        preprocessor_path = str(tmp_path / "preprocessor.joblib")
        trainer.save_all_models(str(tmp_path))
        builder.save(preprocessor_path)

        # Update config to point to tmp paths
        test_config = dict(sample_config)
        test_config["api"] = {
            "model_path": model_path,
            "preprocessor_path": preprocessor_path,
            "max_batch_size": 1000,
        }

        predictor = ChurnPredictor(test_config)
        predictor.load(model_path, preprocessor_path)
        return predictor

    @pytest.fixture
    def example_customer(self) -> dict:
        """A valid customer dict for prediction tests."""
        return {
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 12,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 85.0,
            "TotalCharges": 1020.0,
        }

    def test_predict_single_returns_required_keys(
        self, minimal_predictor, example_customer
    ):
        """Output dict must have all required keys."""
        result = minimal_predictor.predict_single(example_customer)
        required_keys = {"churn_probability", "churn_prediction", "risk_level", "confidence"}
        assert required_keys.issubset(result.keys()), \
            f"Missing keys: {required_keys - result.keys()}"

    def test_churn_probability_in_valid_range(
        self, minimal_predictor, example_customer
    ):
        """churn_probability must be in [0.0, 1.0]."""
        result = minimal_predictor.predict_single(example_customer)
        prob = result["churn_probability"]
        assert 0.0 <= prob <= 1.0, f"Probability out of range: {prob}"

    def test_churn_prediction_is_boolean(self, minimal_predictor, example_customer):
        """churn_prediction must be a boolean (True/False)."""
        result = minimal_predictor.predict_single(example_customer)
        assert isinstance(result["churn_prediction"], bool), \
            f"churn_prediction should be bool, got {type(result['churn_prediction'])}"

    def test_risk_level_low(self, minimal_predictor):
        """Probability 0.1 should map to 'Low' risk."""
        level = minimal_predictor._get_risk_level(0.1)
        assert level == "Low"

    def test_risk_level_medium(self, minimal_predictor):
        """Probability 0.45 should map to 'Medium' risk."""
        level = minimal_predictor._get_risk_level(0.45)
        assert level == "Medium"

    def test_risk_level_high(self, minimal_predictor):
        """Probability 0.75 should map to 'High' risk."""
        level = minimal_predictor._get_risk_level(0.75)
        assert level == "High"

    def test_risk_level_boundary_values(self, minimal_predictor):
        """Test boundary values for risk levels."""
        assert minimal_predictor._get_risk_level(0.29) == "Low"
        assert minimal_predictor._get_risk_level(0.30) == "Medium"
        assert minimal_predictor._get_risk_level(0.59) == "Medium"
        assert minimal_predictor._get_risk_level(0.60) == "High"

    def test_predict_batch_returns_correct_count(
        self, minimal_predictor, example_customer
    ):
        """Batch of N customers should return N predictions."""
        batch = [example_customer] * 5
        results = minimal_predictor.predict_batch(batch)
        assert len(results) == 5

    def test_predict_batch_all_have_required_keys(
        self, minimal_predictor, example_customer
    ):
        """Every result in batch should have all required keys."""
        batch = [example_customer] * 3
        results = minimal_predictor.predict_batch(batch)
        required_keys = {"churn_probability", "churn_prediction", "risk_level", "confidence"}
        for i, result in enumerate(results):
            assert required_keys.issubset(result.keys()), \
                f"Missing keys in result {i}: {required_keys - result.keys()}"

    def test_invalid_input_raises_value_error(self, minimal_predictor):
        """Input missing required columns should raise ValueError."""
        incomplete_customer = {"gender": "Male", "tenure": 12}
        with pytest.raises(ValueError, match="Missing required input columns"):
            minimal_predictor.predict_proba(incomplete_customer)

    def test_predict_before_load_raises_runtime_error(self, sample_config, example_customer):
        """Calling predict before load() should raise RuntimeError."""
        from src.models.predict import ChurnPredictor
        predictor = ChurnPredictor(sample_config)
        with pytest.raises(RuntimeError, match="load()"):
            predictor.predict_single(example_customer)

    def test_get_model_info_returns_expected_keys(self, minimal_predictor):
        """get_model_info() should return the expected metadata keys."""
        info = minimal_predictor.get_model_info()
        required_keys = {"model_type", "is_loaded", "feature_count", "threshold", "model_path"}
        assert required_keys.issubset(info.keys())
        assert info["is_loaded"] is True
        assert info["feature_count"] > 0
