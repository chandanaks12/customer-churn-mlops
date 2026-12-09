# End-to-End MLOps Lifecycle for Customer Churn Prediction Using Streamlit

A complete, runnable, beginner-friendly MLOps project demonstrating the full machine learning lifecycle—from raw data ingestion and validation to leakage-free preprocessing, multi-model training, MLflow experiment tracking, versioned model registry, Streamlit deployment, statistical drift monitoring, and safe automated retraining.

---

## 1. Problem Statement & Objectives

Customer churn directly impacts subscription business revenue. Instead of building a one-off Jupyter notebook model that degrades silently over time, this project implements a reproducible **MLOps lifecycle** that:

- Automatically ingests and validates customer churn data.
- Prevents data leakage using stratified splitting before preprocessing.
- Trains and compares multiple classification algorithms while accounting for class imbalance.
- Tracks every training run in **MLflow** and manages immutable versions in a **Model Registry**.
- Deploys an interactive dark-themed **Streamlit** web application for real-time churn predictions, monitoring, and safe retraining.

---

## 2. Technology Stack

- **Language:** Python 3.13
- **Data Processing:** Pandas, NumPy, SciPy
- **Machine Learning:** Scikit-learn, XGBoost, Joblib
- **Experiment Tracking & Registry:** MLflow (local `mlruns/`), JSON Model Registry (`model_registry.json`)
- **Visualization & UI:** Streamlit, Plotly, Matplotlib, Seaborn
- **Testing:** Pytest

---

## 3. Dataset Description

Uses the public **IBM Telco Customer Churn** dataset saved untouched to `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`.

Key features include:
- Demographics: `gender`, `SeniorCitizen`, `Partner`, `Dependents`
- Account & Tenure: `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`
- Services: `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
- Target: `Churn` (`Yes` / `No`)

If offline or download fails, the loader can generate a clearly labelled synthetic demonstration dataset (`synthetic_telco_churn_demo.csv`) or accept CSV uploads through the Streamlit UI.

---

## 4. Architecture & MLOps Lifecycle

See [docs/architecture.md](docs/architecture.md) for the full system diagram.

```text
Data Collection -> Data Validation -> Preprocessing & Feature Engineering -> Model Training
-> Evaluation -> MLflow Tracking -> Model Registry -> Streamlit Prediction -> Monitoring -> Safe Retraining
```

---

## 5. Project Structure

```text
Customer-Churn-MLOps/
├── app.py                     # 12-section dark-themed Streamlit dashboard
├── requirements.txt           # Project dependencies
├── README.md                  # Documentation
├── .gitignore
├── data/
│   ├── raw/                   # Original untouched CSV & source metadata
│   ├── processed/             # train_processed.csv & test_processed.csv
│   └── reference/             # reference_data.csv (baseline for drift detection)
├── src/
│   ├── __init__.py            # Shared paths & constants
│   ├── data_loader.py         # Dataset download, loading, CSV upload, summary
│   ├── validation.py          # Schema, missing, duplicate, type, range, class checks
│   ├── feature_engineering.py # Leakage-free row-level ChurnFeatureEngineer
│   ├── preprocessing.py       # Stratified split, ColumnTransformer, SelectPercentile
│   ├── train.py               # LR, RF, XGBoost training + MLflow logging
│   ├── evaluate.py            # Metrics, confusion matrix, ROC curve, classification report
│   ├── registry.py            # Local versioned registry with safe promotion guard
│   ├── predict.py             # Single/batch inference, risk tiering, explanations, logging
│   ├── monitoring.py          # KS-test numeric drift, Chi-square cat drift, ground-truth F1
│   └── retraining.py          # Automated safe retraining workflow
├── artifacts/
│   ├── models/                # .joblib models, preprocessors, model_registry.json
│   └── reports/               # JSON reports, PNG charts, prediction_logs.csv
├── tests/
│   └── test_pipeline.py       # Pytest automated test suite
└── docs/
    └── architecture.md        # Lifecycle workflow & design notes
```

---

## 6. Installation & Execution Commands

### Setup Virtual Environment (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run End-to-End Training Pipeline (CLI)
```powershell
.\venv\Scripts\python.exe -c "from src.data_loader import download_telco_dataset, load_raw_dataset; from src.validation import validate_dataset; from src.preprocessing import prepare_and_split_data; from src.train import train_and_log_models; download_telco_dataset(); df = load_raw_dataset(); validate_dataset(df); prep = prepare_and_split_data(df); res = train_and_log_models(prep['X_train'], prep['X_test'], prep['y_train'], prep['y_test']); print(res['best_model_name'], res['best_metrics'])"
```

### Run Automated Tests
```powershell
.\venv\Scripts\pytest.exe -v
```

### Launch Streamlit Dashboard
```powershell
.\venv\Scripts\streamlit.exe run app.py
```

### Deploy on Streamlit Community Cloud
1. Push this project to a GitHub repository. The saved versioned models and preprocessors are included so prediction works after deployment.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), sign in with GitHub and grant access to this private repository.
3. Select **Create app**, choose the repository and `main` branch, and set the app file to `app.py`.
4. Deploy. Streamlit Cloud installs dependencies from `requirements.txt`; this app does not require Streamlit secrets.

The Community Cloud filesystem is ephemeral, so prediction logs, retraining artifacts, and MLflow runs created by the deployed app are not durable across restarts.

### Optional: Launch MLflow Tracking UI
```powershell
.\venv\Scripts\mlflow.exe ui --backend-store-uri mlruns
```

---

## 7. Limitations & Future Scope

- **Local Demonstration Scope:** Prediction logging and monitoring operate on local CSV files (`prediction_logs.csv`) rather than a live Kafka stream or cloud database.
- **Future Enhancements:** Add REST API serving via FastAPI, scheduled drift-triggered retraining via GitHub Actions/Prefect, SHAP waterfall explainability, and Docker containerization.
