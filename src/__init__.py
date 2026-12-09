"""Core configuration and shared paths for Customer Churn MLOps project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_REFERENCE_DIR = DATA_DIR / "reference"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_MODELS_DIR = ARTIFACTS_DIR / "models"
ARTIFACTS_REPORTS_DIR = ARTIFACTS_DIR / "reports"

MLRUNS_DIR = PROJECT_ROOT / "mlruns"
REGISTRY_PATH = ARTIFACTS_MODELS_DIR / "model_registry.json"
PREPROCESSOR_PATH = ARTIFACTS_MODELS_DIR / "preprocessing_pipeline.joblib"
PREDICTION_LOGS_PATH = ARTIFACTS_REPORTS_DIR / "prediction_logs.csv"
MONITORING_REPORT_PATH = ARTIFACTS_REPORTS_DIR / "monitoring_report.json"
VALIDATION_REPORT_PATH = ARTIFACTS_REPORTS_DIR / "validation_report.json"

RAW_DATA_FILENAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
RAW_DATA_PATH = DATA_RAW_DIR / RAW_DATA_FILENAME
DATASET_META_PATH = DATA_RAW_DIR / "dataset_source.json"

TARGET_COL = "Churn"
ID_COL = "customerID"
RANDOM_STATE = 42


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in [
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        DATA_REFERENCE_DIR,
        ARTIFACTS_MODELS_DIR,
        ARTIFACTS_REPORTS_DIR,
        MLRUNS_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
