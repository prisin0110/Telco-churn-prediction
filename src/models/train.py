"""
Model training pipeline for Telco Customer Churn prediction.

WHY THREE MODELS?
  - Logistic Regression: Baseline. Fast, interpretable, great benchmark.
    "If LR gets 80% AUC, beating that meaningfully requires a better model."
  - Random Forest: Ensemble of decision trees. Handles non-linearity, no scaling needed.
    "Bagging reduces variance — many weak learners together = strong learner."
  - XGBoost: Gradient boosting. Generally best out-of-the-box for tabular data.
    "Boosting builds trees sequentially, each correcting the previous one's errors."

WHY GridSearchCV?
  - Systematically tries hyperparameter combinations
  - Uses cross-validation to estimate real performance (not training set performance)
  - Returns the best combination based on validation AUC

WHY MLFLOW?
  - Tracks every experiment run automatically
  - Compare 3 models side-by-side in a clean UI
  - Reproducible: you can re-run the exact best configuration
  - Industry standard for ML experiment tracking

USAGE:
  python src/models/train.py
"""

import json
import os
import sys
import time

import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import pandas as pd
import yaml
from loguru import logger
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from src.data.loader import load_config, load_processed_split
from src.features.build_features import FeatureEngineer, FeaturePipelineBuilder


class ModelTrainer:
    """
    Trains, tunes, and saves three classification models for churn prediction.

    Workflow:
    1. Define models + hyperparameter grids from config
    2. For each model: GridSearchCV with 5-fold stratified CV
    3. Log all experiments to MLflow
    4. Select best model by CV AUC
    5. Save all models to disk
    """

    MODEL_NAMES = ["logistic_regression", "random_forest", "xgboost"]

    def __init__(self, config: dict):
        self.config = config
        self.cv_config = config["training"]
        self.models = {}          # name -> fitted GridSearchCV
        self.cv_scores = {}       # name -> best CV AUC score
        self.best_model_name = None

        # Setup MLflow
        mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(config["mlflow"]["experiment_name"])

    def _get_cv(self) -> StratifiedKFold:
        """
        Stratified K-Fold cross-validation.

        WHY STRATIFIED?
          Same reason as stratified train/test split: preserves the
          26.5% churn ratio in each fold. Without this, some folds
          might have very few churners — noisy evaluation.
        """
        return StratifiedKFold(
            n_splits=self.cv_config["cv_folds"],
            shuffle=True,
            random_state=self.cv_config["random_state"]
        )

    def _get_lr_config(self) -> tuple[LogisticRegression, dict]:
        """
        Logistic Regression: our baseline model.

        HOW LR WORKS (intuitive):
          It learns a weighted sum of features, passes it through
          a sigmoid function, and outputs a probability between 0 and 1.
          Weights (coefficients) are directly interpretable — bigger
          positive weight = stronger predictor of churn.

        KEY PARAMS:
          C: Regularization strength (lower C = stronger regularization).
             Prevents overfitting by penalizing large coefficients.
          class_weight='balanced': Automatically adjusts weights to
             handle the 73/26 class imbalance.
        """
        cfg = self.config["models"]["logistic_regression"]
        model = LogisticRegression(
            max_iter=cfg["max_iter"],
            solver=cfg["solver"],
            class_weight=cfg["class_weight"],
            random_state=cfg["random_state"]
        )
        param_grid = {"C": cfg["param_grid"]["C"]}
        return model, param_grid

    def _get_rf_config(self) -> tuple[RandomForestClassifier, dict]:
        """
        Random Forest: our intermediate model.

        HOW RF WORKS (intuitive):
          Builds many decision trees, each on a random subset of rows and
          features. Each tree votes; the majority vote wins. The randomness
          prevents all trees from making the same mistakes (reduces variance).

        KEY PARAMS:
          n_estimators: More trees = more stable predictions (diminishing returns after 200)
          max_depth: Limits tree depth to prevent overfitting
          class_weight='balanced': Handles class imbalance
        """
        cfg = self.config["models"]["random_forest"]
        model = RandomForestClassifier(
            class_weight=cfg["class_weight"],
            random_state=cfg["random_state"],
            n_jobs=-1
        )
        param_grid = {
            "n_estimators": cfg["param_grid"]["n_estimators"],
            "max_depth": cfg["param_grid"]["max_depth"],
            "min_samples_split": cfg["param_grid"]["min_samples_split"],
        }
        return model, param_grid

    def _get_xgb_config(self) -> tuple[XGBClassifier, dict]:
        """
        XGBoost: our advanced model.

        HOW XGB WORKS (intuitive):
          Builds decision trees SEQUENTIALLY. Each new tree focuses on the
          mistakes (residuals) of the previous trees. Like a student who
          keeps studying their wrong answers. Very powerful for tabular data.

        KEY PARAMS:
          learning_rate: How much each tree corrects errors (lower = more trees needed)
          max_depth: Controls tree complexity
          scale_pos_weight: Handles class imbalance. Set to (neg/pos) ratio = 73/26 ≈ 3.
        """
        cfg = self.config["models"]["xgboost"]
        model = XGBClassifier(
            subsample=cfg["subsample"],
            scale_pos_weight=cfg["scale_pos_weight"],
            eval_metric=cfg["eval_metric"],
            use_label_encoder=False,
            random_state=cfg["random_state"],
            n_jobs=-1,
            verbosity=0
        )
        param_grid = {
            "n_estimators": cfg["param_grid"]["n_estimators"],
            "max_depth": cfg["param_grid"]["max_depth"],
            "learning_rate": cfg["param_grid"]["learning_rate"],
        }
        return model, param_grid

    def train_single_model(
        self,
        name: str,
        estimator,
        param_grid: dict,
        X_train: np.ndarray,
        y_train: pd.Series,
    ) -> GridSearchCV:
        """
        Train a single model with GridSearchCV and log to MLflow.

        Args:
            name: Model name (for logging and file naming)
            estimator: Unfitted sklearn-compatible estimator
            param_grid: Dict of hyperparameter grids to search
            X_train: Transformed training features (numpy array)
            y_train: Training target

        Returns:
            Fitted GridSearchCV object
        """
        logger.info(f"Training {name}...")
        start_time = time.time()

        grid_search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=self._get_cv(),
            scoring=self.cv_config["scoring_metric"],
            n_jobs=self.cv_config.get("n_jobs", -1),
            refit=True,    # refit best model on full training set
            verbose=0,
            return_train_score=True,
        )

        with mlflow.start_run(run_name=f"{name}_{int(time.time())}"):
            grid_search.fit(X_train, y_train)
            elapsed = time.time() - start_time

            # Log to MLflow
            mlflow.log_param("model_type", name)
            mlflow.log_param("cv_folds", self.cv_config["cv_folds"])
            mlflow.log_param("scoring", self.cv_config["scoring_metric"])
            mlflow.log_param("training_time_sec", round(elapsed, 2))

            # Log best hyperparameters
            for param, value in grid_search.best_params_.items():
                mlflow.log_param(f"best_{param}", value if value is not None else "None")

            # Log CV metrics
            best_idx = grid_search.best_index_
            cv_results = grid_search.cv_results_
            mlflow.log_metric("cv_roc_auc_mean", grid_search.best_score_)
            mlflow.log_metric("cv_roc_auc_std", cv_results["std_test_score"][best_idx])
            mlflow.log_metric("cv_train_roc_auc_mean", cv_results["mean_train_score"][best_idx])

            mlflow.set_tag("model_name", name)

        logger.info(
            f"{name} done in {elapsed:.1f}s | "
            f"Best CV AUC: {grid_search.best_score_:.4f} | "
            f"Best params: {grid_search.best_params_}"
        )
        return grid_search

    def train_all(
        self,
        X_train: np.ndarray,
        y_train: pd.Series,
    ) -> dict:
        """
        Train all three models sequentially.

        Returns:
            Dict mapping model name -> fitted GridSearchCV
        """
        model_configs = [
            (*self._get_lr_config(), "logistic_regression"),
            (*self._get_rf_config(), "random_forest"),
            (*self._get_xgb_config(), "xgboost"),
        ]

        for estimator, param_grid, name in model_configs:
            grid_search = self.train_single_model(
                name, estimator, param_grid, X_train, y_train
            )
            self.models[name] = grid_search
            self.cv_scores[name] = grid_search.best_score_

        # Print comparison table
        logger.info("\n" + "=" * 55)
        logger.info("CROSS-VALIDATION RESULTS SUMMARY")
        logger.info("=" * 55)
        for name, score in sorted(self.cv_scores.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"  {name:<25} AUC = {score:.4f}")
        logger.info("=" * 55)

        return self.models

    def select_best_model(self) -> str:
        """
        Select the model with the highest CV AUC score.

        Returns:
            Name of the best model
        """
        if not self.cv_scores:
            raise RuntimeError("No models trained yet. Call train_all() first.")

        self.best_model_name = max(self.cv_scores, key=self.cv_scores.get)
        logger.info(
            f"Best model: {self.best_model_name} "
            f"(CV AUC = {self.cv_scores[self.best_model_name]:.4f})"
        )
        return self.best_model_name

    def save_all_models(self, output_dir: str) -> dict:
        """
        Save all fitted models to disk using joblib.

        Files saved:
        - outputs/models/logistic_regression.joblib
        - outputs/models/random_forest.joblib
        - outputs/models/xgboost.joblib
        - outputs/models/best_model.joblib  (copy of best)
        - outputs/models/model_registry.json  (metadata)

        Returns:
            Dict with model paths and scores
        """
        os.makedirs(output_dir, exist_ok=True)
        registry = {}

        for name, grid_search in self.models.items():
            path = os.path.join(output_dir, f"{name}.joblib")
            joblib.dump(grid_search.best_estimator_, path)
            registry[name] = {
                "path": path,
                "cv_auc": round(self.cv_scores[name], 4),
                "best_params": {
                    k: str(v) for k, v in grid_search.best_params_.items()
                },
            }
            logger.info(f"Saved {name} -> {path}")

        # Save best model separately for easy loading in API
        best_path = os.path.join(output_dir, "best_model.joblib")
        best_estimator = self.models[self.best_model_name].best_estimator_
        joblib.dump(best_estimator, best_path)
        registry["best_model"] = {
            "name": self.best_model_name,
            "path": best_path,
            "cv_auc": round(self.cv_scores[self.best_model_name], 4),
        }
        logger.info(f"Saved best model ({self.best_model_name}) -> {best_path}")

        # Save registry JSON
        registry_path = os.path.join(output_dir, "model_registry.json")
        with open(registry_path, "w") as f:
            json.dump(registry, f, indent=2)
        logger.info(f"Model registry saved -> {registry_path}")

        return registry

    def run_full_training(
        self,
        X_train: np.ndarray,
        y_train: pd.Series,
        output_dir: str
    ) -> str:
        """
        Convenience method: train_all -> select_best_model -> save_all_models.

        Returns:
            Name of the best model
        """
        self.train_all(X_train, y_train)
        self.select_best_model()
        self.save_all_models(output_dir)
        return self.best_model_name


def run_training_pipeline(config_path: str = "config/config.yaml") -> None:
    """
    Top-level function that orchestrates the full training pipeline.

    Steps:
    1. Load config
    2. Load processed splits
    3. Feature engineering (stateless)
    4. Fit ColumnTransformer pipeline (train only!)
    5. Transform test set
    6. Train + save all models
    7. Evaluate all models on test set
    """
    from src.evaluation.metrics import evaluate_all_models

    config = load_config(config_path)
    cfg_data = config["data"]
    cfg_eval = config["evaluation"]

    logger.info("=" * 55)
    logger.info("TELCO CHURN — TRAINING PIPELINE")
    logger.info("=" * 55)

    # Step 1: Load processed data
    X_train, y_train = load_processed_split(
        "train", cfg_data["processed_dir"], cfg_data["target_column"]
    )
    X_test, y_test = load_processed_split(
        "test", cfg_data["processed_dir"], cfg_data["target_column"]
    )

    # Step 2: Feature engineering (no fitting — just adds columns)
    engineer = FeatureEngineer(config)
    X_train_eng = engineer.transform(X_train)
    X_test_eng = engineer.transform(X_test)

    # Step 3: Fit preprocessing pipeline on TRAIN ONLY
    # This is where StandardScaler and OneHotEncoder learn their parameters.
    # Test set uses the same fitted pipeline (no leakage).
    pipeline_builder = FeaturePipelineBuilder(config)
    X_train_t = pipeline_builder.fit_transform(X_train_eng, y_train)
    X_test_t = pipeline_builder.transform(X_test_eng)

    feature_names = pipeline_builder.get_feature_names()
    logger.info(f"Feature matrix: {X_train_t.shape[1]} features after transformation")

    # Step 4: Save the fitted pipeline (needed for inference in the API)
    preprocessor_path = os.path.join(cfg_eval["models_dir"], "preprocessor.joblib")
    pipeline_builder.save(preprocessor_path)

    # Step 5: Train all models
    trainer = ModelTrainer(config)
    best_model_name = trainer.run_full_training(
        X_train_t, y_train, cfg_eval["models_dir"]
    )

    # Step 6: Evaluate all models on the held-out test set
    fitted_models = {
        name: gs.best_estimator_
        for name, gs in trainer.models.items()
    }
    evaluate_all_models(
        models=fitted_models,
        X_test=X_test_t,
        y_test=y_test,
        feature_names=feature_names,
        config=config
    )

    logger.success(f"Training complete. Best model: {best_model_name}")
    logger.info(f"Run 'mlflow ui --backend-store-uri {config['mlflow']['tracking_uri']}' to view experiments")


def main():
    logger.remove()
    logger.add(
        sys.stdout,
        format="{time:HH:mm:ss} | {level} | {message}",
        level="INFO"
    )
    # Also log to file
    os.makedirs("outputs/logs", exist_ok=True)
    logger.add("outputs/logs/pipeline.log", rotation="10 MB", level="DEBUG")

    run_training_pipeline("config/config.yaml")


if __name__ == "__main__":
    main()
