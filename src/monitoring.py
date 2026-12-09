"""Lightweight statistical model and data drift monitoring."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from src import (
    DATA_REFERENCE_DIR,
    MONITORING_REPORT_PATH,
    PREDICTION_LOGS_PATH,
    PREPROCESSOR_PATH,
    TARGET_COL,
    ensure_directories,
)
from src.evaluate import compute_classification_metrics
from src.preprocessing import encode_target, load_preprocessing_pipeline
from src.registry import load_active_model

MONITORED_NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
MONITORED_CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "InternetService",
    "Contract",
    "PaymentMethod",
]


def load_reference_data(path: Path = DATA_REFERENCE_DIR / "reference_data.csv") -> pd.DataFrame:
    """Load reference training split saved during preprocessing."""
    if not path.exists():
        raise FileNotFoundError(f"Reference dataset not found at {path}. Run preprocessing first.")
    df = pd.read_csv(path)
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].astype(str).str.strip().replace("", np.nan),
            errors="coerce",
        )
    return df


def load_prediction_logs(path: Path = PREDICTION_LOGS_PATH) -> pd.DataFrame:
    """Load logged prediction records if available."""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def attach_ground_truth_labels(
    labels: List[str],
    log_path: Path = PREDICTION_LOGS_PATH,
) -> int:
    """Attach ground-truth labels to logged predictions lacking actual_churn."""
    if not log_path.exists():
        return 0
    df = pd.read_csv(log_path)
    missing_mask = df["actual_churn"].isna()
    idx_to_fill = df.index[missing_mask][: len(labels)]
    for i, lbl in zip(idx_to_fill, labels):
        df.loc[i, "actual_churn"] = lbl
    df.to_csv(log_path, index=False)
    return len(idx_to_fill)


def run_monitoring(
    current_df: Optional[pd.DataFrame] = None,
    reference_path: Path = DATA_REFERENCE_DIR / "reference_data.csv",
    log_path: Path = PREDICTION_LOGS_PATH,
    report_path: Path = MONITORING_REPORT_PATH,
    ks_alpha: float = 0.05,
    perf_drop_threshold: float = 0.05,
) -> Dict[str, Any]:
    """Run statistical drift, prediction distribution, missingness, and ground-truth checks."""
    ensure_directories()
    ref_df = load_reference_data(reference_path)

    data_source = "Uploaded/Provided Current Batch"
    if current_df is None:
        current_df = load_prediction_logs(log_path)
        data_source = "Local Prediction Logs"

    if current_df.empty:
        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "mode": "Local Statistical Monitoring (Offline/Logged Demonstration)",
            "data_source": data_source,
            "total_predictions": 0,
            "status": "NO_CURRENT_DATA",
            "message": "No predictions logged yet. Run predictions or upload current data to compute drift.",
            "prediction_distribution": {},
            "missing_value_monitoring": {},
            "numerical_drift": {},
            "categorical_drift": {},
            "ground_truth_performance": None,
            "drift_vs_degradation": {
                "data_drift_detected": False,
                "performance_degradation_detected": False,
                "summary": "Awaiting prediction records.",
            },
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    cur_df = current_df.copy()
    if "TotalCharges" in cur_df.columns:
        cur_df["TotalCharges"] = pd.to_numeric(
            cur_df["TotalCharges"].astype(str).str.strip().replace("", np.nan),
            errors="coerce",
        )

    # 1. Prediction distribution
    pred_dist: Dict[str, Any] = {}
    if "predicted_churn" in cur_df.columns:
        vc = cur_df["predicted_churn"].value_counts()
        pred_dist["counts"] = {str(k): int(v) for k, v in vc.items()}
        pred_dist["percentages"] = {
            str(k): round(float(v) / len(cur_df) * 100.0, 2) for k, v in vc.items()
        }
    if "risk_level" in cur_df.columns:
        rvc = cur_df["risk_level"].value_counts()
        pred_dist["risk_levels"] = {str(k): int(v) for k, v in rvc.items()}
    if "churn_probability" in cur_df.columns:
        pred_dist["avg_churn_probability"] = round(float(cur_df["churn_probability"].mean()), 4)

    # 2. Missing value monitoring (exclude identifier column)
    feature_cols = [
        c for c in ref_df.columns
        if c not in {TARGET_COL, "customerID"} and c in cur_df.columns
    ]
    missing_mon: Dict[str, Any] = {}
    for col in feature_cols:
        cur_miss = int(cur_df[col].isna().sum())
        ref_miss = int(ref_df[col].isna().sum())
        if cur_miss > 0 or ref_miss > 0:
            missing_mon[col] = {
                "current_missing": cur_miss,
                "current_missing_pct": round(cur_miss / max(len(cur_df), 1) * 100.0, 2),
                "reference_missing_pct": round(ref_miss / max(len(ref_df), 1) * 100.0, 2),
            }

    # 3. Numerical drift (Kolmogorov-Smirnov test)
    numerical_drift: Dict[str, Any] = {}
    drifted_numeric_cols: List[str] = []
    for col in MONITORED_NUMERIC_COLS:
        if col in ref_df.columns and col in cur_df.columns:
            ref_vals = pd.to_numeric(ref_df[col], errors="coerce").dropna()
            cur_vals = pd.to_numeric(cur_df[col], errors="coerce").dropna()
            if len(ref_vals) >= 5 and len(cur_vals) >= 5:
                ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
                drifted = bool(p_val < ks_alpha)
                if drifted:
                    drifted_numeric_cols.append(col)
                numerical_drift[col] = {
                    "ks_statistic": round(float(ks_stat), 4),
                    "p_value": round(float(p_val), 6),
                    "drift_detected": drifted,
                    "reference_mean": round(float(ref_vals.mean()), 4),
                    "current_mean": round(float(cur_vals.mean()), 4),
                    "reference_std": round(float(ref_vals.std()), 4),
                    "current_std": round(float(cur_vals.std()), 4),
                }
            elif len(cur_vals) > 0:
                numerical_drift[col] = {
                    "ks_statistic": None,
                    "p_value": None,
                    "drift_detected": False,
                    "note": "Need at least 5 current records for KS test.",
                    "reference_mean": round(float(ref_vals.mean()), 4) if len(ref_vals) else None,
                    "current_mean": round(float(cur_vals.mean()), 4),
                }

    # 4. Categorical distribution changes (Chi-square + max proportion shift)
    categorical_drift: Dict[str, Any] = {}
    drifted_cat_cols: List[str] = []
    for col in MONITORED_CATEGORICAL_COLS:
        if col in ref_df.columns and col in cur_df.columns:
            ref_dist = ref_df[col].dropna().astype(str).value_counts(normalize=True)
            cur_dist = cur_df[col].dropna().astype(str).value_counts(normalize=True)
            all_cats = sorted(set(ref_dist.index).union(set(cur_dist.index)))
            if not all_cats:
                continue

            max_shift = max(abs(float(ref_dist.get(c, 0.0)) - float(cur_dist.get(c, 0.0))) for c in all_cats)
            p_val = None
            chi_drifted = False
            if len(cur_df[col].dropna()) >= 10:
                ref_cnts = ref_df[col].dropna().astype(str).value_counts()
                cur_cnts = cur_df[col].dropna().astype(str).value_counts()
                table = np.array([[int(ref_cnts.get(c, 0)), int(cur_cnts.get(c, 0))] for c in all_cats])
                # Filter zero rows
                table = table[table.sum(axis=1) > 0]
                if table.shape[0] >= 2:
                    _, p_val_raw, _, _ = chi2_contingency(table)
                    p_val = round(float(p_val_raw), 6)
                    chi_drifted = bool(p_val_raw < ks_alpha and max_shift > 0.05)

            drifted = bool(chi_drifted or max_shift > 0.15)
            if drifted:
                drifted_cat_cols.append(col)

            categorical_drift[col] = {
                "p_value": p_val,
                "max_proportion_shift": round(float(max_shift), 4),
                "drift_detected": drifted,
                "reference_distribution": {c: round(float(ref_dist.get(c, 0.0)), 4) for c in all_cats},
                "current_distribution": {c: round(float(cur_dist.get(c, 0.0)), 4) for c in all_cats},
            }

    # 5. Ground-truth model performance (when actual labels are available)
    ground_truth_perf: Optional[Dict[str, Any]] = None
    perf_degradation = False
    gt_col = None
    for candidate_col in ["actual_churn", TARGET_COL]:
        if candidate_col in cur_df.columns and cur_df[candidate_col].notna().sum() > 0:
            gt_col = candidate_col
            break

    if gt_col is not None:
        labeled_df = cur_df.dropna(subset=[gt_col]).copy()
        if len(labeled_df) >= 2:
            try:
                y_true = encode_target(labeled_df[gt_col]).to_numpy()
                if len(np.unique(y_true)) >= 1:
                    if "predicted_churn" in labeled_df.columns and "churn_probability" in labeled_df.columns:
                        y_pred = (
                            labeled_df["predicted_churn"].astype(str).str.strip().str.lower() == "churn"
                        ).astype(int).to_numpy()
                        y_prob = labeled_df["churn_probability"].astype(float).to_numpy()
                        active_entry = None
                        try:
                            _, active_entry = load_active_model()
                        except Exception:
                            pass
                    else:
                        model, active_entry = load_active_model()
                        prep_path = Path(active_entry.get("preprocessor_path", PREPROCESSOR_PATH))
                        pipeline = load_preprocessing_pipeline(prep_path if prep_path.exists() else PREPROCESSOR_PATH)
                        X_gt = pipeline.transform(labeled_df.drop(columns=[gt_col], errors="ignore"))
                        y_pred = model.predict(X_gt)
                        y_prob = model.predict_proba(X_gt)[:, 1] if hasattr(model, "predict_proba") else None

                    eval_res = compute_classification_metrics(y_true, y_pred, y_prob)
                    cur_f1 = float(eval_res["metrics"]["f1_score"])
                    baseline_f1 = (
                        float(active_entry["metrics"]["f1_score"])
                        if active_entry and active_entry.get("metrics")
                        else None
                    )
                    f1_delta = round(cur_f1 - baseline_f1, 4) if baseline_f1 is not None else None
                    if f1_delta is not None and f1_delta < -perf_drop_threshold:
                        perf_degradation = True

                    ground_truth_perf = {
                        "labeled_samples": int(len(labeled_df)),
                        "current_metrics": eval_res["metrics"],
                        "baseline_f1": baseline_f1,
                        "f1_delta": f1_delta,
                        "performance_degradation_detected": perf_degradation,
                    }
            except Exception as exc:
                ground_truth_perf = {"error": str(exc)}

    data_drift_detected = len(drifted_numeric_cols) > 0 or len(drifted_cat_cols) > 0

    if data_drift_detected and perf_degradation:
        diagnosis = (
            "Both input data drift AND model performance degradation detected. "
            "Retraining on recent labeled data is strongly recommended."
        )
    elif data_drift_detected and not perf_degradation:
        diagnosis = (
            "Input data drift detected (feature distributions shifted vs reference), "
            "but model performance degradation has NOT been observed (or insufficient labeled ground truth). "
            "Monitor incoming labels closely."
        )
    elif not data_drift_detected and perf_degradation:
        diagnosis = (
            "Model performance degradation detected WITHOUT significant input feature drift "
            "(possible concept drift: relationship between features and churn changed). Retraining recommended."
        )
    else:
        diagnosis = "No significant input data drift or model performance degradation detected."

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": "Local Statistical Monitoring (Offline/Logged Demonstration)",
        "data_source": data_source,
        "reference_samples": int(len(ref_df)),
        "total_predictions": int(len(cur_df)),
        "status": "ALERT" if (data_drift_detected or perf_degradation) else "HEALTHY",
        "prediction_distribution": pred_dist,
        "missing_value_monitoring": missing_mon,
        "numerical_drift": numerical_drift,
        "categorical_drift": categorical_drift,
        "drifted_numeric_columns": drifted_numeric_cols,
        "drifted_categorical_columns": drifted_cat_cols,
        "ground_truth_performance": ground_truth_perf,
        "drift_vs_degradation": {
            "data_drift_detected": data_drift_detected,
            "performance_degradation_detected": perf_degradation,
            "summary": diagnosis,
        },
    }

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_monitoring_report(path: Path = MONITORING_REPORT_PATH) -> Optional[Dict[str, Any]]:
    """Load saved monitoring report JSON if available."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
