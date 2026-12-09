"""Model evaluation metrics, reports, and visual artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src import ARTIFACTS_REPORTS_DIR, ensure_directories

EVALUATION_REPORT_PATH = ARTIFACTS_REPORTS_DIR / "evaluation_report.json"


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Calculate actual Accuracy, Precision, Recall, F1-score, ROC-AUC, and confusion matrix."""
    metrics: Dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": None,
    }

    roc_data = None
    if y_proba is not None and len(np.unique(y_true)) == 2:
        proba_pos = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, proba_pos)), 4)
        fpr, tpr, _ = roc_curve(y_true, proba_pos)
        roc_data = {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
            "auc": metrics["roc_auc"],
        }

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cls_report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["No Churn", "Churn"],
        output_dict=True,
        zero_division=0,
    )
    cls_report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["No Churn", "Churn"],
        zero_division=0,
    )

    return {
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "classification_report_dict": cls_report_dict,
        "classification_report_text": cls_report_text,
        "roc_curve": roc_data,
    }


def _save_confusion_matrix_plot(cm: List[List[int]], model_name: str, save_path: Path) -> None:
    """Save confusion matrix heatmap PNG."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn (0)", "Churn (1)"],
        yticklabels=["No Churn (0)", "Churn (1)"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _save_roc_comparison_plot(model_evals: Dict[str, Dict[str, Any]], save_path: Path) -> None:
    """Save combined ROC curve PNG for all evaluated models."""
    fig, ax = plt.subplots(figsize=(6.5, 5))
    plotted = False
    for model_name, ev in model_evals.items():
        roc_data = ev.get("roc_curve")
        if roc_data:
            ax.plot(
                roc_data["fpr"],
                roc_data["tpr"],
                linewidth=2,
                label=f"{model_name} (AUC = {roc_data['auc']:.4f})",
            )
            plotted = True

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    ax.set_title("ROC Curve Comparison")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    if plotted:
        ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _save_model_comparison_plot(model_evals: Dict[str, Dict[str, Any]], save_path: Path) -> None:
    """Save grouped bar chart comparing metrics across trained models."""
    metric_names = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    model_names = list(model_evals.keys())
    x = np.arange(len(metric_names))
    width = 0.8 / max(len(model_names), 1)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for idx, m_name in enumerate(model_names):
        vals = [model_evals[m_name]["metrics"].get(metric) or 0.0 for metric in metric_names]
        offset = (idx - (len(model_names) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width=width, label=m_name)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"])
    ax.set_ylim(0, 1.12)
    ax.set_title("Model Performance Comparison")
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def evaluate_and_save_reports(
    evaluated_models: Dict[str, Dict[str, Any]],
    best_model_name: str,
    reports_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Persist evaluation metrics, classification reports, and plots to artifacts/reports/."""
    ensure_directories()
    reports_dir = reports_dir or ARTIFACTS_REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)

    plot_paths: Dict[str, str] = {}
    for model_name, ev in evaluated_models.items():
        safe_key = model_name.lower().replace(" ", "_")
        cm_path = reports_dir / f"confusion_matrix_{safe_key}.png"
        _save_confusion_matrix_plot(ev["confusion_matrix"], model_name, cm_path)
        plot_paths[f"confusion_matrix_{safe_key}"] = str(cm_path)

        txt_path = reports_dir / f"classification_report_{safe_key}.txt"
        txt_path.write_text(ev["classification_report_text"], encoding="utf-8")

    roc_path = reports_dir / "roc_curve_comparison.png"
    _save_roc_comparison_plot(evaluated_models, roc_path)
    plot_paths["roc_curve_comparison"] = str(roc_path)

    comp_path = reports_dir / "model_comparison.png"
    _save_model_comparison_plot(evaluated_models, comp_path)
    plot_paths["model_comparison"] = str(comp_path)

    full_report = {
        "best_model": best_model_name,
        "models": evaluated_models,
        "plot_paths": plot_paths,
    }
    (reports_dir / "evaluation_report.json").write_text(
        json.dumps(full_report, indent=2), encoding="utf-8"
    )
    return full_report


def load_evaluation_report(path: Path = EVALUATION_REPORT_PATH) -> Optional[Dict[str, Any]]:
    """Load saved evaluation report JSON if available."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
