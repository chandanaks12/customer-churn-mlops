"""Automated retraining workflow with safe active-model protection."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import pandas as pd

from src import ARTIFACTS_REPORTS_DIR, TARGET_COL, ensure_directories
from src.data_loader import load_raw_dataset
from src.evaluate import compute_classification_metrics
from src.preprocessing import encode_target, load_preprocessing_pipeline, prepare_and_split_data
from src.registry import get_active_model_entry, load_active_model, register_model_version
from src.train import train_and_log_models
from src.validation import validate_dataset

RETRAINING_LOG_PATH = ARTIFACTS_REPORTS_DIR / "retraining_history.json"


def _append_retraining_history(record: Dict[str, Any], path: Path = RETRAINING_LOG_PATH) -> None:
    ensure_directories()
    history = []
    if path.exists():
        try:
            history = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            history = []
    history.insert(0, record)
    path.write_text(json.dumps(history[:50], indent=2), encoding="utf-8")


def load_retraining_history(path: Path = RETRAINING_LOG_PATH) -> list[Dict[str, Any]]:
    """Load previous retraining run summaries."""
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def retrain_models(
    new_labeled_df: Optional[pd.DataFrame] = None,
    min_f1_improvement: float = 0.0,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """
    Execute end-to-end retraining on updated labeled data:
    1. Merge base dataset with updated labeled records (if supplied).
    2. Validate combined dataset.
    3. Preprocess and split with stratification.
    4. Train candidate models and log to MLflow.
    5. Compare best candidate against active model.
    6. Save new version and promote ONLY if it meets evaluation criteria; otherwise preserve active model.
    """
    ensure_directories()

    if progress_callback:
        progress_callback("Loading updated labeled dataset...", 0.1)

    base_df = load_raw_dataset()
    added_rows = 0

    if new_labeled_df is not None and not new_labeled_df.empty:
        if TARGET_COL not in new_labeled_df.columns:
            raise ValueError(f"Updated dataset must contain target column '{TARGET_COL}'.")
        valid_new = new_labeled_df.dropna(subset=[TARGET_COL]).copy()
        added_rows = int(len(valid_new))
        # Align columns and merge
        common_cols = [c for c in base_df.columns if c in valid_new.columns]
        combined_df = pd.concat([base_df, valid_new[common_cols]], ignore_index=True)
        if "customerID" in combined_df.columns:
            combined_df = combined_df.drop_duplicates(subset=["customerID"], keep="last").reset_index(drop=True)
    else:
        combined_df = base_df

    if progress_callback:
        progress_callback("Validating combined dataset...", 0.2)

    val_report = validate_dataset(combined_df, save_report=True)
    if val_report["status"] == "FAILED":
        raise ValueError(f"Retraining aborted: dataset validation failed: {val_report['issues']}")

    if progress_callback:
        progress_callback("Running preprocessing & stratified split...", 0.35)

    prep_result = prepare_and_split_data(combined_df, save_outputs=True)

    # Snapshot current active model BEFORE training new version.
    # Use the active model's recorded unseen-test metrics so we never evaluate it
    # on a re-split test set that overlaps with its own training rows.
    previous_active_entry = get_active_model_entry()
    baseline_metrics: Optional[Dict[str, Any]] = (
        previous_active_entry.get("metrics") if previous_active_entry else None
    )

    if progress_callback:
        progress_callback("Training candidate models & logging to MLflow...", 0.5)

    train_res = train_and_log_models(
        X_train=prep_result["X_train"],
        X_test=prep_result["X_test"],
        y_train=prep_result["y_train"],
        y_test=prep_result["y_test"],
        experiment_name="Customer_Churn_Retraining",
        auto_register=False,
    )

    candidate_metrics = train_res["best_metrics"]
    candidate_f1 = float(candidate_metrics.get("f1_score") or 0.0)
    candidate_auc = float(candidate_metrics.get("roc_auc") or 0.0)

    # Evaluate promotion criterion against active model
    should_promote = False
    if previous_active_entry is None:
        should_promote = True
        decision_reason = "No existing active model; promoted retrained model as initial active version."
    else:
        active_f1 = float((baseline_metrics or {}).get("f1_score") or 0.0)
        active_auc = float((baseline_metrics or {}).get("roc_auc") or 0.0)

        if candidate_f1 > active_f1 + min_f1_improvement or (
            abs(candidate_f1 - active_f1) <= 1e-6 and candidate_auc > active_auc
        ):
            should_promote = True
            decision_reason = (
                f"Promoted new model ({train_res['best_model_name']}): "
                f"F1={candidate_f1:.4f} (AUC={candidate_auc:.4f}) outperformed active "
                f"{previous_active_entry['version']} F1={active_f1:.4f} (AUC={active_auc:.4f})."
            )
        else:
            should_promote = False
            decision_reason = (
                f"Preserved active model {previous_active_entry['version']} "
                f"({previous_active_entry['model_name']}, F1={active_f1:.4f}): "
                f"retrained candidate ({train_res['best_model_name']}, F1={candidate_f1:.4f}) "
                f"did not meet promotion criterion (min improvement={min_f1_improvement:.4f})."
            )

    # Always register the new version so full lineage is recorded; promote only if criteria met
    reg_entry, promoted = register_model_version(
        model_name=train_res["best_model_name"],
        model_key=train_res["best_model_key"],
        metrics=candidate_metrics,
        params=train_res["best_params"],
        artifact_path=train_res["versioned_model_path"],
        preprocessor_path=train_res["versioned_preprocessor_path"],
        mlflow_run_id=train_res["best_run_id"],
        auto_promote=should_promote,
        min_f1_improvement=min_f1_improvement,
    )

    result_summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_training_records": int(len(combined_df)),
        "added_labeled_records": added_rows,
        "new_version": reg_entry["version"],
        "candidate_model": train_res["best_model_name"],
        "candidate_metrics": candidate_metrics,
        "previous_active_version": previous_active_entry["version"] if previous_active_entry else None,
        "previous_active_metrics": baseline_metrics,
        "promoted": promoted,
        "active_version_after": get_active_model_entry()["version"] if get_active_model_entry() else None,
        "decision_reason": decision_reason,
    }
    _append_retraining_history(result_summary)

    if progress_callback:
        progress_callback("Retraining workflow finished.", 1.0)

    return result_summary
