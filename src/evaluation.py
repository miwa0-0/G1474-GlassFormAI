"""Visualization and diagnostic reporting helpers."""

from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, confusion_matrix

from src.config import RESULTS_DIR


def plot_roc_curves(
    trained_models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_path: Path = RESULTS_DIR / "roc_curves.png",
) -> None:
    """Plot ROC curves for all trained classifiers on the test set."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, model in trained_models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Chance")
    ax.set_title("Baseline Classifier ROC Curves (Test Set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    save_path: Path = RESULTS_DIR / "confusion_matrix.png",
) -> None:
    """Plot confusion matrix for the best classifier."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-Glass (0)", "Glass (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_feature_importances(
    importance_df: pd.DataFrame,
    top_n: int = 15,
    title: str = "Top Features by RandomForest Importance",
    save_path: Path = RESULTS_DIR / "top_features.png",
) -> None:
    """Plot horizontal bar chart of the top_n most important features."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    top_df = importance_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=top_df, x="importance", y="feature", ax=ax, color="#2563eb")
    ax.set_title(title)
    ax.set_xlabel("Importance")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_regression_predictions(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    target_name: str = "dmax",
    save_path: Path = RESULTS_DIR / "regression_pred_vs_actual.png",
) -> None:
    """Plot predicted vs. actual values for the best regressor."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    y_pred = model.predict(X_test)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, y_pred, alpha=0.65, edgecolors="k", linewidth=0.4)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1.2)
    ax.set_xlabel(f"Actual {target_name}")
    ax.set_ylabel(f"Predicted {target_name}")
    ax.set_title(f"{model_name} — Predicted vs. Actual {target_name}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
