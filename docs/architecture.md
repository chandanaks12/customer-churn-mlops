# System Architecture — Customer Churn Prediction MLOps

## 1. End-to-End Lifecycle Flow

```text
DATA COLLECTION (data_loader.py)
       │  IBM Telco Customer Churn CSV -> data/raw/
       ▼
DATA VALIDATION (validation.py)
       │  Schema, missing values, duplicates, types, class balance -> validation_report.json
       ▼
DATA PREPROCESSING & FEATURE ENGINEERING (feature_engineering.py, preprocessing.py)
       │  Leakage-free stratified split -> data/reference/ + data/processed/
       │  ColumnTransformer + SelectPercentile -> preprocessing_pipeline.joblib
       ▼
MODEL TRAINING (train.py)
       │  Logistic Regression, Random Forest, XGBoost (class-imbalance aware)
       ▼
MODEL EVALUATION (evaluate.py)
       │  Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix, ROC Curve -> artifacts/reports/
       ▼
MLFLOW EXPERIMENT TRACKING (train.py -> mlruns/)
       │  Logs parameters, metrics, model binaries, and evaluation charts
       ▼
MODEL REGISTRY (registry.py -> model_registry.json)
       │  Semantic versioning (v1, v2, ...), active/archived status, safe F1 promotion guard
       ▼
DEPLOYMENT & PREDICTION (predict.py + app.py)
       │  Real-time customer prediction form, risk tiering, feature explanations, prediction_logs.csv
       ▼
MODEL MONITORING (monitoring.py)
       │  KS-test numerical drift, Chi-square categorical drift, missingness, ground-truth F1 check
       ▼
MODEL RETRAINING (retraining.py)
          Merges updated labeled data -> validates -> retrains -> promotes only if F1 improves
```

## 2. Design Principles

1. **Zero Data Leakage**: `train_test_split` with `stratify=y` is always executed *before* fitting `ChurnFeatureEngineer`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, and `SelectPercentile`.
2. **Immutable Versioned Artifacts**: Each registered model version stores its own versioned model file (`model_v<N>_<key>.joblib`) and its matching preprocessor (`preprocessor_v<N>.joblib`), preventing cross-version schema drift.
3. **Safe Model Promotion**: Automated training and retraining never overwrite a higher-performing active model with a worse model.
4. **Separation of Data Drift vs. Performance Degradation**: `monitoring.py` reports statistical feature shifts (Kolmogorov-Smirnov / Chi-square) separately from ground-truth F1 degradation.
