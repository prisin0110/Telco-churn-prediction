"""
Model evaluation module: metrics, visualizations, and reports.

WHY THESE SPECIFIC METRICS?

  Accuracy: BAD for imbalanced data. A model predicting "No Churn" always
            gets 73.5% accuracy but is completely useless.

  AUC-ROC:  Measures ability to distinguish churners from non-churners
            across ALL possible thresholds. 0.5 = random, 1.0 = perfect.
            Great for comparing models. Primary metric.

  Precision: Of customers predicted to churn, how many actually did?
             (Minimizes false alarms — don't want to call everyone at-risk)

  Recall:   Of customers who actually churned, how many did we catch?
             (Minimizes missed churners — each missed churner = lost revenue)

  F1 Score: Harmonic mean of precision and recall. Use when both matter.

  PR-AUC:   Area under Precision-Recall curve. Better than ROC-AUC when
             class imbalance is severe. Shows the precision-recall trade-off.

CONFUSION MATRIX INTERPRETATION (for churn):
  True Positive (TP): Predicted churn, actually churned -> caught it!
  False Positive (FP): Predicted churn, didn't churn -> unnecessary call
  True Negative (TN): Predicted no churn, didn't churn -> correct
  False Negative (FN): Predicted no churn, actually churned -> MISSED! (bad)
"""

import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from loguru import logger
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    model_name: str,
    threshold: float = 0.5
) -> dict:
    """
    Compute a comprehensive set of classification metrics.

    Args:
        y_true: Ground truth labels (0/1)
        y_pred: Predicted labels (0/1)
        y_proba: Predicted probabilities for class 1
        model_name: Name for logging/reporting
        threshold: Decision threshold (default 0.5)

    Returns:
        Dict with all metrics including confusion matrix values
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "model_name": model_name,
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
        "pr_auc": round(average_precision_score(y_true, y_proba), 4),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "threshold": threshold,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "classification_report": classification_report(
            y_true, y_pred, target_names=["No Churn", "Churn"], zero_division=0
        ),
    }

    logger.info(
        f"{model_name} | AUC={metrics['roc_auc']:.4f} | "
        f"PR-AUC={metrics['pr_auc']:.4f} | "
        f"F1={metrics['f1']:.4f} | "
        f"Recall={metrics['recall']:.4f} | "
        f"Precision={metrics['precision']:.4f}"
    )
    return metrics


def plot_roc_curves(
    models_results: dict,
    output_path: str
) -> None:
    """
    Plot ROC curves for all models on a single chart.

    HOW TO READ ROC CURVE:
      - X axis: False Positive Rate (FPR) = FP / (FP + TN)
      - Y axis: True Positive Rate (TPR) = TP / (TP + FN) = Recall
      - Diagonal line = random classifier (AUC = 0.5)
      - Better models = curves closer to top-left corner

    Args:
        models_results: {model_name: {"y_proba": ..., "y_true": ...}}
        output_path: PNG file path to save the plot
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

    for (name, data), color in zip(models_results.items(), colors):
        fpr, tpr, _ = roc_curve(data["y_true"], data["y_proba"])
        auc = roc_auc_score(data["y_true"], data["y_proba"])
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC = {auc:.3f})")

    # Random classifier reference line
    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random (AUC = 0.500)', alpha=0.6)
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color='gray')

    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate (Recall)', fontsize=12)
    ax.set_title('ROC Curves — Model Comparison', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=120, bbox_inches='tight')
    plt.close()
    logger.info(f"ROC curves saved -> {output_path}")


def plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    output_path: str
) -> None:
    """
    Plot a confusion matrix heatmap for a single model.

    HOW TO READ:
      - Row = actual class, Column = predicted class
      - Top-left: True Negatives (correctly said "won't churn")
      - Bottom-right: True Positives (correctly identified churners)
      - Top-right: False Positives (said churn, but customer stayed)
      - Bottom-left: False Negatives (missed churners — most costly!)

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        model_name: Used in the title
        output_path: PNG file path to save
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum() * 100

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        ax=ax,
        cbar=False,
        linewidths=0.5,
        xticklabels=['No Churn', 'Churn'],
        yticklabels=['No Churn', 'Churn']
    )

    # Add percentage annotations
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.7, f'({cm_pct[i, j]:.1f}%)',
                    ha='center', va='center', fontsize=9, color='gray')

    acc = accuracy_score(y_true, y_pred)
    ax.set_title(f'Confusion Matrix — {model_name}\n(Accuracy: {acc:.3f})', fontsize=12)
    ax.set_ylabel('Actual', fontsize=11)
    ax.set_xlabel('Predicted', fontsize=11)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=120, bbox_inches='tight')
    plt.close()
    logger.info(f"Confusion matrix saved -> {output_path}")


def plot_feature_importance(
    model,
    feature_names: list[str],
    model_name: str,
    top_n: int = 20,
    output_path: str = None
) -> None:
    """
    Plot horizontal bar chart of feature importances.

    For Logistic Regression: uses |coefficient| as importance
    For Random Forest / XGBoost: uses feature_importances_ attribute

    WHY FEATURE IMPORTANCE MATTERS:
      It tells us WHICH customer attributes most influence churn prediction.
      This is invaluable for business decisions:
      "Contract type is the top predictor — let's offer discounts to
       month-to-month customers to switch to annual contracts."

    Args:
        model: Fitted sklearn/xgboost model
        feature_names: List of feature names (from pipeline_builder.get_feature_names())
        model_name: Used in the title
        top_n: Show only top N features
        output_path: PNG file path (optional)
    """
    # Extract importances based on model type
    model_class = type(model).__name__

    if model_class == "LogisticRegression":
        importances = np.abs(model.coef_[0])
        importance_label = "Absolute Coefficient"
    elif hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        importance_label = "Feature Importance (Gini)"
    else:
        logger.warning(f"Model {model_class} has no feature importance attribute")
        return

    # Build DataFrame and sort
    fi_df = pd.DataFrame({
        "feature": feature_names[:len(importances)],
        "importance": importances
    }).sort_values("importance", ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(10, max(5, top_n * 0.35)))
    colors = ['#e74c3c' if v > fi_df['importance'].median() else '#3498db'
              for v in fi_df['importance']]
    ax.barh(fi_df['feature'][::-1], fi_df['importance'][::-1],
            color=colors[::-1], edgecolor='white', alpha=0.85)
    ax.set_title(f'Top {top_n} Feature Importances — {model_name}',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel(importance_label, fontsize=11)
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=120, bbox_inches='tight')
        plt.close()
        logger.info(f"Feature importance plot saved -> {output_path}")
    else:
        plt.show()


def plot_precision_recall_curves(
    models_results: dict,
    output_path: str
) -> None:
    """
    Plot Precision-Recall curves for all models.

    WHY PR CURVES?
      When classes are imbalanced, ROC curves can be overly optimistic.
      PR curves show performance specifically for the positive (minority) class.
      A model with high PR-AUC is better at identifying churners.

    Args:
        models_results: {model_name: {"y_proba": ..., "y_true": ...}}
        output_path: PNG file path to save
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

    for (name, data), color in zip(models_results.items(), colors):
        precision, recall, _ = precision_recall_curve(data["y_true"], data["y_proba"])
        pr_auc = average_precision_score(data["y_true"], data["y_proba"])
        ax.plot(recall, precision, color=color, lw=2, label=f"{name} (PR-AUC = {pr_auc:.3f})")

    # Baseline: random classifier (= fraction of positive class)
    baseline = data["y_true"].mean()
    ax.axhline(y=baseline, color='gray', linestyle='--', lw=1.5,
               label=f'Random (PR-AUC = {baseline:.3f})')

    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curves — Model Comparison', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=120, bbox_inches='tight')
    plt.close()
    logger.info(f"PR curves saved -> {output_path}")


def plot_models_comparison_bar(
    all_metrics: dict,
    output_path: str
) -> None:
    """
    Bar chart comparing all models across multiple metrics.

    Args:
        all_metrics: {model_name: metrics_dict}
        output_path: PNG file path to save
    """
    metric_cols = ["roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy"]
    metric_labels = ["ROC-AUC", "PR-AUC", "F1", "Precision", "Recall", "Accuracy"]

    model_names = list(all_metrics.keys())
    x = np.arange(len(metric_cols))
    width = 0.8 / len(model_names)
    colors = ['#3498db', '#e74c3c', '#2ecc71']

    fig, ax = plt.subplots(figsize=(13, 5))
    for i, (name, color) in enumerate(zip(model_names, colors)):
        values = [all_metrics[name][m] for m in metric_cols]
        offset = (i - len(model_names) / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=name, color=color, alpha=0.85, edgecolor='white')
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=7, rotation=45)

    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison — All Metrics', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=120, bbox_inches='tight')
    plt.close()
    logger.info(f"Model comparison chart saved -> {output_path}")


def evaluate_all_models(
    models: dict,
    X_test: np.ndarray,
    y_test: pd.Series,
    feature_names: list[str],
    config: dict
) -> dict:
    """
    Run full evaluation for all models and generate all plots + report.

    Args:
        models: {model_name: fitted estimator}
        X_test: Transformed test features
        y_test: Test labels
        feature_names: Feature names for importance plots
        config: Full config dict

    Returns:
        Dict mapping model_name -> metrics dict
    """
    plots_dir = config["evaluation"]["plots_dir"]
    reports_dir = config["evaluation"]["reports_dir"]
    threshold = config["evaluation"]["threshold"]
    top_n = config["evaluation"].get("top_n_features", 20)

    all_metrics = {}
    models_results_for_curves = {}

    logger.info("\n" + "=" * 55)
    logger.info("MODEL EVALUATION ON TEST SET")
    logger.info("=" * 55)

    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)

        metrics = compute_classification_metrics(y_test, y_pred, y_proba, name, threshold)
        all_metrics[name] = metrics

        models_results_for_curves[name] = {"y_true": y_test, "y_proba": y_proba}

        # Confusion matrix per model
        plot_confusion_matrix(
            y_test, y_pred, name,
            os.path.join(plots_dir, f"confusion_matrix_{name.replace(' ', '_')}.png")
        )

        # Feature importance per model
        plot_feature_importance(
            model, feature_names, name, top_n,
            os.path.join(plots_dir, f"feature_importance_{name.replace(' ', '_')}.png")
        )

    # Multi-model comparison plots
    plot_roc_curves(models_results_for_curves, os.path.join(plots_dir, "roc_curves.png"))
    plot_precision_recall_curves(models_results_for_curves, os.path.join(plots_dir, "pr_curves.png"))
    plot_models_comparison_bar(all_metrics, os.path.join(plots_dir, "model_comparison_bar.png"))

    # Print comparison table
    logger.info("\n" + "=" * 75)
    logger.info(f"{'Model':<25} {'ROC-AUC':>8} {'PR-AUC':>8} {'F1':>8} {'Recall':>8} {'Precision':>10}")
    logger.info("-" * 75)
    for name, m in all_metrics.items():
        logger.info(
            f"{name:<25} {m['roc_auc']:>8.4f} {m['pr_auc']:>8.4f} "
            f"{m['f1']:>8.4f} {m['recall']:>8.4f} {m['precision']:>10.4f}"
        )
    logger.info("=" * 75)

    # Identify best model
    best_model = max(all_metrics, key=lambda x: all_metrics[x]["roc_auc"])
    logger.info(f"Best model by ROC-AUC: {best_model}")

    # Save JSON report
    generate_model_report(all_metrics, os.path.join(reports_dir, "model_comparison.json"))

    return all_metrics


def generate_model_report(all_metrics: dict, output_path: str) -> None:
    """
    Save a JSON report summarizing all model evaluation results.

    This report can be displayed in the README or accessed by the API
    at the /model-info endpoint.

    Args:
        all_metrics: {model_name: metrics_dict}
        output_path: JSON file path to save
    """
    best_model = max(all_metrics, key=lambda x: all_metrics[x]["roc_auc"])

    report = {
        "timestamp": datetime.now().isoformat(),
        "best_model": best_model,
        "best_roc_auc": all_metrics[best_model]["roc_auc"],
        "models": {}
    }

    for name, metrics in all_metrics.items():
        # Exclude classification_report string (too verbose for JSON)
        report["models"][name] = {
            k: v for k, v in metrics.items()
            if k != "classification_report"
        }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Model report saved -> {output_path}")
