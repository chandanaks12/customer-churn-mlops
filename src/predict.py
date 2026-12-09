"""Inference, risk classification, explanation, and prediction logging."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src import PREDICTION_LOGS_PATH, PREPROCESSOR_PATH, ensure_directories
from src.preprocessing import get_selected_feature_names, load_preprocessing_pipeline
from src.registry import load_active_model, resolve_artifact_path


def classify_risk(churn_prob: float) -> str:
    """Map churn probability to interpretable business risk tier."""
    if churn_prob >= 0.70:
        return "High Risk"
    if churn_prob >= 0.40:
        return "Medium Risk"
    return "Low Risk"


def explain_prediction(
    customer_data: Dict[str, Any],
    churn_prob: float,
    model: Any,
    pipeline: Any,
    X_transformed: np.ndarray,
) -> List[str]:
    """Generate clear, grounded explanation combining customer inputs and model drivers."""
    reasons: List[str] = []

    # Grounded model-level feature attribution
    try:
        feat_names = get_selected_feature_names(pipeline)
        row_vals = X_transformed[0]
        if hasattr(model, "coef_"):
            contributions = row_vals * model.coef_[0]
            top_idx = np.argsort(np.abs(contributions))[::-1][:3]
            for i in top_idx:
                direction = "increases" if contributions[i] > 0 else "reduces"
                clean_name = feat_names[i].replace("num__", "").replace("cat__", "")
                reasons.append(f"Model feature '{clean_name}' {direction} churn likelihood.")
        elif hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            top_idx = np.argsort(importances)[::-1][:3]
            for i in top_idx:
                clean_name = feat_names[i].replace("num__", "").replace("cat__", "")
                reasons.append(
                    f"Top model driver '{clean_name}' (importance={importances[i]:.3f}) factored into score."
                )
    except Exception:
        pass

    # Grounded customer attribute signals
    contract = str(customer_data.get("Contract", ""))
    tenure = float(customer_data.get("tenure", 0) or 0)
    monthly = float(customer_data.get("MonthlyCharges", 0) or 0)
    internet = str(customer_data.get("InternetService", ""))

    if contract == "Month-to-month":
        reasons.append("Month-to-month contract carries higher flexibility to cancel.")
    elif contract in {"One year", "Two year"}:
        reasons.append(f"{contract} contract provides stronger retention stability.")

    if tenure < 12:
        reasons.append(f"Short tenure ({int(tenure)} months) is typically associated with elevated early churn.")
    elif tenure >= 36:
        reasons.append(f"Long tenure ({int(tenure)} months) indicates stronger customer loyalty.")

    if internet == "Fiber optic" and monthly >= 70:
        reasons.append(f"Fiber optic plan with higher monthly charges (${monthly:.2f}) increases price sensitivity.")

    if not reasons:
        reasons.append(f"Predicted churn probability is {churn_prob * 100:.1f}% based on combined profile.")

    return reasons


def log_predictions(
    input_df: pd.DataFrame,
    pred_labels: List[str],
    pred_probs: List[float],
    model_version: str,
    actual_labels: Optional[List[Any]] = None,
    log_path: Path = PREDICTION_LOGS_PATH,
) -> Path:
    """Append prediction records to local CSV log for monitoring."""
    ensure_directories()
    log_df = input_df.copy()
    log_df["predicted_churn"] = pred_labels
    log_df["churn_probability"] = [round(float(p), 4) for p in pred_probs]
    log_df["risk_level"] = [classify_risk(float(p)) for p in pred_probs]
    log_df["model_version"] = model_version
    log_df["prediction_timestamp"] = datetime.now(timezone.utc).isoformat()
    log_df["actual_churn"] = actual_labels if actual_labels is not None else np.nan

    if log_path.exists():
        existing = pd.read_csv(log_path)
        combined = pd.concat([existing, log_df], ignore_index=True)
        combined.to_csv(log_path, index=False)
    else:
        log_df.to_csv(log_path, index=False)

    return log_path


def predict_single_customer(
    customer_data: Dict[str, Any],
    log_result: bool = True,
    log_path: Path = PREDICTION_LOGS_PATH,
) -> Dict[str, Any]:
    """Predict churn probability and risk level for a single customer using the active model."""
    model, entry = load_active_model()
    prep_path = resolve_artifact_path(entry.get("preprocessor_path", PREPROCESSOR_PATH))
    if not prep_path.exists():
        prep_path = PREPROCESSOR_PATH
    pipeline = load_preprocessing_pipeline(prep_path)

    input_df = pd.DataFrame([customer_data])
    X_proc = pipeline.transform(input_df)

    pred_int = int(model.predict(X_proc)[0])
    if hasattr(model, "predict_proba"):
        churn_prob = float(model.predict_proba(X_proc)[0][1])
    else:
        churn_prob = float(pred_int)

    pred_label = "Churn" if pred_int == 1 else "No Churn"
    risk_level = classify_risk(churn_prob)
    explanation = explain_prediction(customer_data, churn_prob, model, pipeline, X_proc)

    if log_result:
        log_predictions(
            input_df=input_df,
            pred_labels=[pred_label],
            pred_probs=[churn_prob],
            model_version=entry["version"],
            log_path=log_path,
        )

    return {
        "prediction": pred_int,
        "prediction_label": pred_label,
        "churn_probability": round(churn_prob, 4),
        "risk_level": risk_level,
        "model_version": entry["version"],
        "model_name": entry["model_name"],
        "explanation": explanation,
    }


def predict_batch(
    df: pd.DataFrame,
    log_result: bool = True,
    log_path: Path = PREDICTION_LOGS_PATH,
) -> pd.DataFrame:
    """Run batch churn predictions using the active registered model."""
    model, entry = load_active_model()
    prep_path = resolve_artifact_path(entry.get("preprocessor_path", PREPROCESSOR_PATH))
    if not prep_path.exists():
        prep_path = PREPROCESSOR_PATH
    pipeline = load_preprocessing_pipeline(prep_path)

    X_input = df.drop(columns=["Churn"], errors="ignore").copy()
    X_proc = pipeline.transform(X_input)
    preds = model.predict(X_proc)
    probs = (
        model.predict_proba(X_proc)[:, 1]
        if hasattr(model, "predict_proba")
        else preds.astype(float)
    )

    labels = ["Churn" if int(p) == 1 else "No Churn" for p in preds]
    actuals = df["Churn"].tolist() if "Churn" in df.columns else None

    if log_result:
        log_predictions(
            input_df=X_input,
            pred_labels=labels,
            pred_probs=probs.tolist(),
            model_version=entry["version"],
            actual_labels=actuals,
            log_path=log_path,
        )

    out = df.copy()
    out["predicted_churn"] = labels
    out["churn_probability"] = np.round(probs, 4)
    out["risk_level"] = [classify_risk(float(p)) for p in probs]
    out["model_version"] = entry["version"]
    return out
