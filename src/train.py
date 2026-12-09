"""Model training, MLflow experiment tracking, and artifact persistence."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src import (
    ARTIFACTS_MODELS_DIR,
    ARTIFACTS_REPORTS_DIR,
    MLRUNS_DIR,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    ensure_directories,
)
from src.evaluate import compute_classification_metrics, evaluate_and_save_reports
from src.registry import load_registry, register_model_version

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except Exception:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False

MLFLOW_SUMMARY_PATH = ARTIFACTS_REPORTS_DIR / "mlflow_runs.json"


def get_mlflow_tracking_uri() -> str:
    """Return local SQLite tracking URI for MLflow (recommended in MLflow 3.x)."""
    ensure_directories()
    db_path = (MLRUNS_DIR / "mlflow.db").resolve()
    return f"sqlite:///{db_path.as_posix()}"


def get_candidate_models(
    y_train: np.ndarray, random_state: int = RANDOM_STATE
) -> List[Tuple[str, str, Any, Dict[str, Any]]]:
    """Build candidate classification models with class imbalance handling."""
    neg_count = int((y_train == 0).sum())
    pos_count = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = round(neg_count / pos_count, 4)

    lr_params = {
        "max_iter": 1000,
        "class_weight": "balanced",
        "solver": "lbfgs",
        "C": 1.0,
        "random_state": random_state,
    }
    rf_params = {
        "n_estimators": 200,
        "max_depth": 12,
        "min_samples_leaf": 3,
        "class_weight": "balanced",
        "random_state": random_state,
        "n_jobs": -1,
    }

    candidates: List[Tuple[str, str, Any, Dict[str, Any]]] = [
        ("Logistic Regression", "logistic_regression", LogisticRegression(**lr_params), lr_params),
        ("Random Forest", "random_forest", RandomForestClassifier(**rf_params), rf_params),
    ]

    if XGBOOST_AVAILABLE and XGBClassifier is not None:
        xgb_params = {
            "n_estimators": 200,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": scale_pos_weight,
            "eval_metric": "logloss",
            "random_state": random_state,
            "n_jobs": -1,
        }
        candidates.append(("XGBoost", "xgboost", XGBClassifier(**xgb_params), xgb_params))

    return candidates


def train_and_log_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    experiment_name: str = "Customer_Churn_Prediction",
    random_state: int = RANDOM_STATE,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    auto_register: bool = True,
) -> Dict[str, Any]:
    """Train candidate models, evaluate them, log to MLflow, and save artifacts."""
    ensure_directories()

    tracking_uri = get_mlflow_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    candidates = get_candidate_models(y_train, random_state=random_state)
    evaluated_models: Dict[str, Dict[str, Any]] = {}
    trained_objects: Dict[str, Any] = {}
    model_params_map: Dict[str, Dict[str, Any]] = {}
    model_keys_map: Dict[str, str] = {}
    mlflow_runs: List[Dict[str, Any]] = []

    total = len(candidates)
    for idx, (model_name, model_key, model, params) in enumerate(candidates):
        if progress_callback:
            progress_callback(f"Training {model_name}...", idx / max(total, 1))

        with mlflow.start_run(run_name=f"{model_key}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}") as run:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

            eval_res = compute_classification_metrics(y_test, y_pred, y_proba)
            metrics = eval_res["metrics"]

            # Persist model artifact
            model_path = ARTIFACTS_MODELS_DIR / f"{model_key}.joblib"
            joblib.dump(model, model_path)

            # Log to MLflow
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("model_key", model_key)
            mlflow.log_param("train_samples", int(len(y_train)))
            mlflow.log_param("test_samples", int(len(y_test)))
            mlflow.log_param("num_features", int(X_train.shape[1]))
            mlflow.log_params(params)

            loggable_metrics = {k: float(v) for k, v in metrics.items() if v is not None}
            mlflow.log_metrics(loggable_metrics)

            try:
                mlflow.sklearn.log_model(model, name="model")
            except TypeError:
                try:
                    mlflow.sklearn.log_model(model, artifact_path="model")
                except Exception:
                    mlflow.log_artifact(str(model_path), artifact_path="model_joblib")
            except Exception:
                mlflow.log_artifact(str(model_path), artifact_path="model_joblib")

            run_record = {
                "run_id": run.info.run_id,
                "experiment_name": experiment_name,
                "model_name": model_name,
                "model_key": model_key,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "params": params,
                "metrics": metrics,
                "artifact_path": str(model_path),
            }
            mlflow_runs.append(run_record)

            evaluated_models[model_name] = eval_res
            trained_objects[model_name] = model
            model_params_map[model_name] = params
            model_keys_map[model_name] = model_key

    # Select best model based on F1-score (tie-breaker: ROC-AUC)
    best_model_name = max(
        evaluated_models.keys(),
        key=lambda m: (
            float(evaluated_models[m]["metrics"].get("f1_score") or 0.0),
            float(evaluated_models[m]["metrics"].get("roc_auc") or 0.0),
        ),
    )
    best_model_key = model_keys_map[best_model_name]
    best_model_obj = trained_objects[best_model_name]
    best_metrics = evaluated_models[best_model_name]["metrics"]
    best_params = model_params_map[best_model_name]
    best_run_id = next(
        (r["run_id"] for r in mlflow_runs if r["model_name"] == best_model_name), None
    )

    # Save best_model.joblib
    best_model_path = ARTIFACTS_MODELS_DIR / "best_model.joblib"
    joblib.dump(best_model_obj, best_model_path)

    # Generate and save evaluation plots & JSON report
    evaluation_report = evaluate_and_save_reports(evaluated_models, best_model_name)

    # Attach evaluation artifacts to the best MLflow run
    if best_run_id:
        with mlflow.start_run(run_id=best_run_id):
            for plot_path in evaluation_report.get("plot_paths", {}).values():
                if Path(plot_path).exists():
                    mlflow.log_artifact(plot_path, artifact_path="evaluation_plots")

    # Persist local MLflow summary JSON for fast UI rendering
    existing_runs: List[Dict[str, Any]] = []
    if MLFLOW_SUMMARY_PATH.exists():
        try:
            existing_runs = json.loads(MLFLOW_SUMMARY_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing_runs = []
    combined_runs = mlflow_runs + existing_runs
    MLFLOW_SUMMARY_PATH.write_text(json.dumps(combined_runs[:100], indent=2), encoding="utf-8")

    # Versioned immutable copies for registry
    reg_snapshot = load_registry()
    next_ver = len(reg_snapshot["versions"]) + 1
    versioned_model_path = ARTIFACTS_MODELS_DIR / f"model_v{next_ver}_{best_model_key}.joblib"
    joblib.dump(best_model_obj, versioned_model_path)

    versioned_preprocessor_path = ARTIFACTS_MODELS_DIR / f"preprocessor_v{next_ver}.joblib"
    if PREPROCESSOR_PATH.exists():
        shutil.copy2(PREPROCESSOR_PATH, versioned_preprocessor_path)
    else:
        versioned_preprocessor_path = PREPROCESSOR_PATH

    registry_entry = None
    promoted = False
    if auto_register:
        registry_entry, promoted = register_model_version(
            model_name=best_model_name,
            model_key=best_model_key,
            metrics=best_metrics,
            params=best_params,
            artifact_path=versioned_model_path,
            preprocessor_path=versioned_preprocessor_path,
            mlflow_run_id=best_run_id,
            auto_promote=True,
        )

    if progress_callback:
        progress_callback("Training and evaluation complete!", 1.0)

    return {
        "best_model_name": best_model_name,
        "best_model_key": best_model_key,
        "best_model_path": str(best_model_path),
        "versioned_model_path": str(versioned_model_path),
        "versioned_preprocessor_path": str(versioned_preprocessor_path),
        "best_metrics": best_metrics,
        "best_params": best_params,
        "best_run_id": best_run_id,
        "evaluated_models": evaluated_models,
        "evaluation_report": evaluation_report,
        "mlflow_runs": mlflow_runs,
        "registry_entry": registry_entry,
        "promoted": promoted,
        "xgboost_used": XGBOOST_AVAILABLE,
    }


def get_mlflow_experiments_df(experiment_name: str = "Customer_Churn_Prediction") -> pd.DataFrame:
    """Query local MLflow tracking store and return experiment runs as a DataFrame."""
    try:
        mlflow.set_tracking_uri(get_mlflow_tracking_uri())
        exp = mlflow.get_experiment_by_name(experiment_name)
        if exp is not None:
            runs_df = mlflow.search_runs(experiment_ids=[exp.experiment_id])
            if not runs_df.empty:
                return runs_df
    except Exception:
        pass

    if MLFLOW_SUMMARY_PATH.exists():
        rows = json.loads(MLFLOW_SUMMARY_PATH.read_text(encoding="utf-8"))
        flat_rows = []
        for r in rows:
            item = {
                "run_id": r.get("run_id"),
                "model_name": r.get("model_name"),
                "timestamp": r.get("timestamp"),
            }
            for mk, mv in (r.get("metrics") or {}).items():
                item[f"metrics.{mk}"] = mv
            flat_rows.append(item)
        return pd.DataFrame(flat_rows)

    return pd.DataFrame()
