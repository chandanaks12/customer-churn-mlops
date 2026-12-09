"""Automated pytest suite covering the end-to-end Customer Churn MLOps pipeline."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_loader import generate_synthetic_telco_dataset, load_raw_dataset
from src.evaluate import compute_classification_metrics
from src.monitoring import run_monitoring
from src.predict import classify_risk, predict_batch, predict_single_customer
from src.preprocessing import encode_target, prepare_and_split_data
from src.registry import (
    get_active_model_entry,
    list_model_versions,
    load_active_model,
    promote_model_version,
    register_model_version,
    save_registry,
)
from src.retraining import retrain_models
from src.train import train_and_log_models
from src.validation import validate_dataset


@pytest.fixture()
def sample_df(tmp_path: Path) -> pd.DataFrame:
    """Create a deterministic synthetic dataset for isolated unit/integration tests."""
    csv_path = generate_synthetic_telco_dataset(
        n_samples=300, save_path=tmp_path / "test_telco.csv", seed=42, save_metadata=False
    )
    return load_raw_dataset(csv_path, coerce_total_charges=True)


def test_data_loading_and_total_charges(sample_df: pd.DataFrame) -> None:
    assert not sample_df.empty
    assert len(sample_df) == 300
    assert "Churn" in sample_df.columns
    assert pd.api.types.is_numeric_dtype(sample_df["TotalCharges"])


def test_data_validation_passes_and_catches_issues(sample_df: pd.DataFrame, tmp_path: Path) -> None:
    report = validate_dataset(sample_df, save_report=False)
    assert report["status"] in {"PASSED", "PASSED_WITH_WARNINGS"}
    assert report["summary"]["rows"] == 300

    # Empty dataset fails
    empty_report = validate_dataset(pd.DataFrame(), save_report=False)
    assert empty_report["status"] == "FAILED"

    # Missing target fails
    no_target = sample_df.drop(columns=["Churn"])
    bad_report = validate_dataset(no_target, save_report=False)
    assert bad_report["status"] == "FAILED"


def test_preprocessing_prevents_leakage_and_transforms(sample_df: pd.DataFrame) -> None:
    res = prepare_and_split_data(sample_df, test_size=0.2, save_outputs=False)
    assert res["X_train"].shape[0] == 240
    assert res["X_test"].shape[0] == 60
    assert res["X_train"].shape[1] == res["X_test"].shape[1]
    assert not np.isnan(res["X_train"]).any()
    assert not np.isnan(res["X_test"]).any()
    # customerID must be excluded from engineered features
    assert not any("customerID" in f for f in res["selected_features"])


def test_encode_target() -> None:
    s = pd.Series(["Yes", "No", "yes", "NO"])
    encoded = encode_target(s)
    assert encoded.tolist() == [1, 0, 1, 0]


def test_load_active_model_resolves_stale_registry_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.registry

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    artifact_path = models_dir / "model.joblib"
    joblib.dump({"model": "portable"}, artifact_path)
    registry_path = tmp_path / "registry.json"

    monkeypatch.setattr(src.registry, "ARTIFACTS_MODELS_DIR", models_dir)
    save_registry(
        {
            "active_version": "v1",
            "versions": [
                {
                    "version": "v1",
                    "artifact_path": r"C:\old-machine\models\model.joblib",
                }
            ],
        },
        registry_path,
    )

    model, _ = load_active_model(registry_path=registry_path)
    assert model == {"model": "portable"}


def test_model_training_evaluation_and_registry(
    sample_df: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Redirect artifacts & mlruns into tmp_path so tests never pollute real workspace artifacts
    import src
    import src.evaluate
    import src.preprocessing
    import src.registry
    import src.train

    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    mlruns_dir = tmp_path / "mlruns"
    ref_dir = tmp_path / "reference"
    proc_dir = tmp_path / "processed"
    for d in [models_dir, reports_dir, mlruns_dir, ref_dir, proc_dir]:
        d.mkdir(parents=True, exist_ok=True)

    reg_path = models_dir / "model_registry.json"
    prep_path = models_dir / "preprocessing_pipeline.joblib"

    monkeypatch.setattr(src, "ARTIFACTS_MODELS_DIR", models_dir)
    monkeypatch.setattr(src, "ARTIFACTS_REPORTS_DIR", reports_dir)
    monkeypatch.setattr(src, "MLRUNS_DIR", mlruns_dir)
    monkeypatch.setattr(src, "REGISTRY_PATH", reg_path)
    monkeypatch.setattr(src, "PREPROCESSOR_PATH", prep_path)

    monkeypatch.setattr(src.preprocessing, "ARTIFACTS_REPORTS_DIR", reports_dir)
    monkeypatch.setattr(src.preprocessing, "DATA_REFERENCE_DIR", ref_dir)
    monkeypatch.setattr(src.preprocessing, "DATA_PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(src.preprocessing, "PREPROCESSOR_PATH", prep_path)

    monkeypatch.setattr(src.evaluate, "ARTIFACTS_REPORTS_DIR", reports_dir)

    monkeypatch.setattr(src.registry, "ARTIFACTS_MODELS_DIR", models_dir)
    monkeypatch.setattr(src.registry, "REGISTRY_PATH", reg_path)
    monkeypatch.setattr(src.registry, "PREPROCESSOR_PATH", prep_path)

    monkeypatch.setattr(src.train, "ARTIFACTS_MODELS_DIR", models_dir)
    monkeypatch.setattr(src.train, "ARTIFACTS_REPORTS_DIR", reports_dir)
    monkeypatch.setattr(src.train, "MLRUNS_DIR", mlruns_dir)
    monkeypatch.setattr(src.train, "PREPROCESSOR_PATH", prep_path)
    monkeypatch.setattr(src.train, "MLFLOW_SUMMARY_PATH", reports_dir / "mlflow_runs.json")

    # Monkeypatch default args where bound at function definition time
    prep_res = src.preprocessing.prepare_and_split_data(sample_df, save_outputs=True)
    assert prep_path.exists()
    assert (ref_dir / "reference_data.csv").exists()

    train_res = src.train.train_and_log_models(
        prep_res["X_train"],
        prep_res["X_test"],
        prep_res["y_train"],
        prep_res["y_test"],
        experiment_name="Test_Churn_Experiment",
        auto_register=False,
    )
    assert train_res["best_model_name"] in {"Logistic Regression", "Random Forest", "XGBoost"}
    assert 0.0 <= train_res["best_metrics"]["f1_score"] <= 1.0
    assert Path(train_res["best_model_path"]).exists()
    # Also make sure registry artifact check uses isolated reports_dir
    assert (reports_dir / "evaluation_report.json").exists()
    assert (reports_dir / "roc_curve_comparison.png").exists()
    assert (reports_dir / "model_comparison.png").exists()

    # Register v1 and verify safe promotion guard against worse v2
    v1, promoted_v1 = register_model_version(
        model_name=train_res["best_model_name"],
        model_key=train_res["best_model_key"],
        metrics={"f1_score": 0.75, "roc_auc": 0.82, "accuracy": 0.80, "precision": 0.72, "recall": 0.78},
        params={},
        artifact_path=train_res["versioned_model_path"],
        preprocessor_path=prep_path,
        auto_promote=True,
        registry_path=reg_path,
    )
    assert promoted_v1 is True

    v2, promoted_v2 = register_model_version(
        model_name="Worse Candidate",
        model_key="worse_candidate",
        metrics={"f1_score": 0.50, "roc_auc": 0.60, "accuracy": 0.65, "precision": 0.50, "recall": 0.50},
        params={},
        artifact_path=train_res["versioned_model_path"],
        preprocessor_path=prep_path,
        auto_promote=True,
        registry_path=reg_path,
    )
    assert promoted_v2 is False
    assert get_active_model_entry(reg_path)["version"] == v1["version"]

    ok_block, _ = promote_model_version(v2["version"], allow_downgrade=False, registry_path=reg_path)
    assert ok_block is False


def test_prediction_and_monitoring_on_saved_artifacts(sample_df: pd.DataFrame, tmp_path: Path) -> None:
    # Uses active project artifacts if already trained, or skips gracefully if run before initial pipeline
    from src import REGISTRY_PATH

    if not REGISTRY_PATH.exists():
        pytest.skip("Project models not yet trained in artifacts/models/.")

    model, entry = load_active_model()
    assert model is not None
    assert entry["status"] == "active"

    customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 3,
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
        "MonthlyCharges": 89.5,
        "TotalCharges": 268.5,
    }
    pred = predict_single_customer(
        customer, log_result=True, log_path=tmp_path / "pred_log.csv"
    )
    assert pred["prediction_label"] in {"Churn", "No Churn"}
    assert 0.0 <= pred["churn_probability"] <= 1.0
    assert pred["risk_level"] in {"Low Risk", "Medium Risk", "High Risk"}
    assert len(pred["explanation"]) >= 1

    # Batch prediction + monitoring on synthetic current batch
    batch_out = predict_batch(
        sample_df.head(40), log_result=True, log_path=tmp_path / "batch_log.csv"
    )
    assert len(batch_out) == 40

    mon_report = run_monitoring(
        current_df=pd.read_csv(tmp_path / "batch_log.csv"),
        report_path=tmp_path / "mon_report.json",
    )
    assert mon_report["total_predictions"] == 40
    assert "numerical_drift" in mon_report
    assert "categorical_drift" in mon_report
    assert mon_report["ground_truth_performance"] is not None


def test_risk_classification() -> None:
    assert classify_risk(0.85) == "High Risk"
    assert classify_risk(0.55) == "Medium Risk"
    assert classify_risk(0.15) == "Low Risk"


def test_retraining_preserves_better_active_model(
    sample_df: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify retraining never overwrites a stronger active model when min_f1_improvement is high."""
    import src
    import src.data_loader
    import src.evaluate
    import src.preprocessing
    import src.registry
    import src.retraining
    import src.train

    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    mlruns_dir = tmp_path / "mlruns"
    ref_dir = tmp_path / "reference"
    proc_dir = tmp_path / "processed"
    for d in [models_dir, reports_dir, mlruns_dir, ref_dir, proc_dir]:
        d.mkdir(parents=True, exist_ok=True)

    reg_path = models_dir / "model_registry.json"
    prep_path = models_dir / "preprocessing_pipeline.joblib"
    raw_csv = tmp_path / "raw_sample.csv"
    sample_df.to_csv(raw_csv, index=False)

    monkeypatch.setattr(src, "ARTIFACTS_MODELS_DIR", models_dir)
    monkeypatch.setattr(src, "ARTIFACTS_REPORTS_DIR", reports_dir)
    monkeypatch.setattr(src, "MLRUNS_DIR", mlruns_dir)
    monkeypatch.setattr(src, "REGISTRY_PATH", reg_path)
    monkeypatch.setattr(src, "PREPROCESSOR_PATH", prep_path)

    monkeypatch.setattr(src.preprocessing, "ARTIFACTS_REPORTS_DIR", reports_dir)
    monkeypatch.setattr(src.preprocessing, "DATA_REFERENCE_DIR", ref_dir)
    monkeypatch.setattr(src.preprocessing, "DATA_PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(src.preprocessing, "PREPROCESSOR_PATH", prep_path)

    monkeypatch.setattr(src.evaluate, "ARTIFACTS_REPORTS_DIR", reports_dir)
    monkeypatch.setattr(src.registry, "ARTIFACTS_MODELS_DIR", models_dir)
    monkeypatch.setattr(src.registry, "REGISTRY_PATH", reg_path)
    monkeypatch.setattr(src.registry, "PREPROCESSOR_PATH", prep_path)

    monkeypatch.setattr(src.train, "ARTIFACTS_MODELS_DIR", models_dir)
    monkeypatch.setattr(src.train, "ARTIFACTS_REPORTS_DIR", reports_dir)
    monkeypatch.setattr(src.train, "MLRUNS_DIR", mlruns_dir)
    monkeypatch.setattr(src.train, "PREPROCESSOR_PATH", prep_path)
    monkeypatch.setattr(src.train, "MLFLOW_SUMMARY_PATH", reports_dir / "mlflow_runs.json")

    monkeypatch.setattr(src.retraining, "ARTIFACTS_REPORTS_DIR", reports_dir)
    monkeypatch.setattr(src.retraining, "RETRAINING_LOG_PATH", reports_dir / "retraining_history.json")
    monkeypatch.setattr(src.retraining, "load_raw_dataset", lambda: load_raw_dataset(raw_csv))

    # Seed active v1 with high F1=0.95 using real artifact
    prep_res = src.preprocessing.prepare_and_split_data(sample_df, save_outputs=True)
    train_res = src.train.train_and_log_models(
        prep_res["X_train"], prep_res["X_test"], prep_res["y_train"], prep_res["y_test"],
        experiment_name="Test_Retrain_Exp", auto_register=False,
    )
    register_model_version(
        model_name="Strong Baseline",
        model_key="strong_baseline",
        metrics={"f1_score": 0.95, "roc_auc": 0.98, "accuracy": 0.95, "precision": 0.95, "recall": 0.95},
        params={},
        artifact_path=train_res["versioned_model_path"],
        preprocessor_path=prep_path,
        auto_promote=True,
        registry_path=reg_path,
    )

    # Patch registry helpers used inside retraining to use isolated reg_path
    monkeypatch.setattr(src.retraining, "get_active_model_entry", lambda: get_active_model_entry(reg_path))
    monkeypatch.setattr(
        src.retraining,
        "register_model_version",
        lambda **kwargs: register_model_version(**kwargs, registry_path=reg_path),
    )

    rt = src.retraining.retrain_models(new_labeled_df=sample_df.head(20), min_f1_improvement=0.0)
    assert rt["promoted"] is False
    assert rt["active_version_after"] == "v1"
    assert get_active_model_entry(reg_path)["version"] == "v1"
