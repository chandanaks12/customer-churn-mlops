"""Streamlit Dashboard: End-to-End MLOps Lifecycle for Customer Churn Prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import (
    ARTIFACTS_REPORTS_DIR,
    DATA_PROCESSED_DIR,
    DATA_REFERENCE_DIR,
    MLRUNS_DIR,
    PREDICTION_LOGS_PATH,
    TARGET_COL,
)
from src.data_loader import (
    download_telco_dataset,
    get_dataset_metadata,
    get_dataset_summary,
    load_raw_dataset,
    save_uploaded_dataset,
)
from src.evaluate import load_evaluation_report
from src.monitoring import (
    attach_ground_truth_labels,
    load_monitoring_report,
    load_prediction_logs,
    run_monitoring,
)
from src.predict import predict_batch, predict_single_customer
from src.preprocessing import prepare_and_split_data
from src.registry import (
    get_active_model_entry,
    get_best_registered_version,
    list_model_versions,
    promote_model_version,
)
from src.retraining import load_retraining_history, retrain_models
from src.train import get_mlflow_experiments_df, train_and_log_models
from src.validation import validate_dataset

st.set_page_config(
    page_title="Customer Churn MLOps Platform",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom dashboard theme
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: #F3F6FA;
    }
    [data-testid="stHeader"] {
        background: rgba(243, 246, 250, 0.88);
    }
    .block-container {
        max-width: 1440px;
        padding-top: 1.6rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.6rem;
    }
    [data-testid="stSidebar"] h1 {
        color: #132238;
        font-size: 1.1rem;
        letter-spacing: -0.035em;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #64748B;
    }
    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 0.2rem;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        padding: 0.55rem 0.7rem;
        border-radius: 0.7rem;
        transition: background-color 120ms ease, color 120ms ease;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: #F1F5F9;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: #E8F5F3;
        color: #0F766E;
        font-weight: 600;
    }
    .main-header {
        position: relative;
        overflow: hidden;
        background: linear-gradient(118deg, #10243A 0%, #124B55 62%, #0F766E 100%);
        padding: 1.9rem 2rem;
        border-radius: 18px;
        border: 1px solid rgba(255, 255, 255, 0.14);
        margin-bottom: 1.5rem;
        box-shadow: 0 12px 30px rgba(15, 35, 54, 0.12);
    }
    .main-header::after {
        content: "";
        position: absolute;
        width: 15rem;
        height: 15rem;
        right: -3rem;
        top: -8rem;
        border: 1px solid rgba(255, 255, 255, 0.13);
        border-radius: 50%;
        box-shadow: 0 0 0 2rem rgba(255, 255, 255, 0.035),
                    0 0 0 4rem rgba(255, 255, 255, 0.025);
        pointer-events: none;
    }
    .hero-eyebrow {
        display: block;
        margin-bottom: 0.55rem;
        color: #99F6E4;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
    }
    .main-header h1 {
        margin: 0;
        font-size: clamp(1.55rem, 3vw, 2.1rem);
        letter-spacing: -0.04em;
        color: #F8FAFC;
    }
    .main-header p {
        max-width: 58rem;
        margin: 0.55rem 0 0;
        color: #D7E8E9;
        font-size: 0.94rem;
        line-height: 1.55;
    }
    div[data-testid="stMetric"] {
        min-height: 6.3rem;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 1rem 1.1rem;
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(15, 35, 54, 0.045);
    }
    [data-testid="stMetricLabel"] {
        color: #64748B;
        font-size: 0.83rem;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: #10243A;
        font-size: 1.6rem;
        font-weight: 700;
        letter-spacing: -0.035em;
    }
    div[data-testid="stPlotlyChart"] {
        padding: 0.3rem;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        background: #FFFFFF;
        box-shadow: 0 4px 14px rgba(15, 35, 54, 0.035);
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        overflow: hidden;
    }
    div[data-testid="stButton"] > button {
        border-radius: 9px;
        font-weight: 600;
        transition: transform 120ms ease, box-shadow 120ms ease;
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        background: #0F766E;
        border-color: #0F766E;
        color: #FFFFFF;
    }
    div[data-testid="stButton"] > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 5px 12px rgba(15, 118, 110, 0.16);
    }
    [data-testid="stTabs"] button {
        font-weight: 600;
    }
    hr {
        border-color: #E2E8F0;
    }
    @media (max-width: 700px) {
        .block-container {
            padding: 1rem 1rem 2rem;
        }
        .main-header {
            padding: 1.4rem 1.3rem;
            border-radius: 14px;
        }
    }
    .status-pill {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_dataset() -> pd.DataFrame:
    """Load current raw dataset safely, downloading if missing."""
    try:
        return load_raw_dataset()
    except Exception:
        download_telco_dataset()
        return load_raw_dataset()


def _load_preprocessing_summary() -> Dict[str, Any] | None:
    path = ARTIFACTS_REPORTS_DIR / "preprocessing_summary.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _load_validation_report() -> Dict[str, Any] | None:
    path = ARTIFACTS_REPORTS_DIR / "validation_report.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


# Sidebar Navigation
SECTIONS = [
    "Dashboard Overview",
    "Dataset Explorer",
    "Data Validation",
    "Data Preprocessing",
    "Model Training",
    "Model Evaluation",
    "MLflow Experiments",
    "Model Registry",
    "Customer Churn Prediction",
    "Model Monitoring",
    "Model Retraining",
    "About Project",
]

with st.sidebar:
    st.title("Customer Churn MLOps")
    st.caption("RETENTION INTELLIGENCE")
    page = st.radio("Navigation", SECTIONS, index=0)

    st.divider()
    active_entry = get_active_model_entry()
    if active_entry:
        st.success(
            f"**Active Model:** {active_entry['version']} ({active_entry['model_name']})\n\n"
            f"**F1-Score:** {active_entry['metrics'].get('f1_score', 'N/A')}"
        )
    else:
        st.warning("No active model registered yet. Train models in **Model Training**.")

    meta = get_dataset_metadata()
    if meta.get("is_synthetic"):
        st.warning("Dataset: Synthetic Demonstration Fallback")
    else:
        st.info(f"Dataset: {meta.get('source_type', 'IBM Telco Churn')}")


# Header banner
st.markdown(
    """
    <div class="main-header">
        <span class="hero-eyebrow">CUSTOMER RETENTION INTELLIGENCE</span>
        <h1>Customer Churn MLOps Studio</h1>
        <p>From trusted customer data to monitored predictions — explore, train, evaluate, and manage the full churn-model lifecycle.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 1. DASHBOARD OVERVIEW
# ==============================================================================
if page == "Dashboard Overview":
    df = _get_dataset()
    eval_report = load_evaluation_report()
    active_entry = get_active_model_entry()
    best_entry = get_best_registered_version()

    total_customers = len(df)
    churn_mask = df[TARGET_COL].astype(str).str.strip().str.lower().isin(["yes", "1", "true"]) if TARGET_COL in df.columns else pd.Series([False] * len(df))
    churned_customers = int(churn_mask.sum())
    churn_pct = (churned_customers / total_customers * 100.0) if total_customers > 0 else 0.0

    best_model_name = "Not Trained"
    best_f1 = 0.0
    if eval_report and eval_report.get("best_model"):
        best_model_name = eval_report["best_model"]
        best_f1 = eval_report["models"][best_model_name]["metrics"].get("f1_score", 0.0)
    elif best_entry:
        best_model_name = best_entry["model_name"]
        best_f1 = best_entry["metrics"].get("f1_score", 0.0)

    active_ver = active_entry["version"] if active_entry else "None"

    st.caption("PORTFOLIO SNAPSHOT")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Churned Customers", f"{churned_customers:,}")
    c3.metric("Churn Rate", f"{churn_pct:.2f}%")
    c4, c5, c6 = st.columns(3)
    c4.metric("Best Model", best_model_name)
    c5.metric("Best F1-Score", f"{best_f1:.4f}" if best_f1 else "N/A")
    c6.metric("Active Version", active_ver)

    st.divider()
    col_a, col_b = st.columns(2)

    with col_a:
        if TARGET_COL in df.columns:
            churn_counts = df[TARGET_COL].astype(str).value_counts().reset_index()
            churn_counts.columns = ["Churn", "Count"]
            fig_churn = px.pie(
                churn_counts,
                names="Churn",
                values="Count",
                hole=0.48,
                title="Churn Distribution",
                color="Churn",
                color_discrete_map={"No": "#10B981", "Yes": "#EF4444"},
                template="plotly_white",
            )
            st.plotly_chart(fig_churn, use_container_width=True)

    with col_b:
        if "Contract" in df.columns and TARGET_COL in df.columns:
            contract_df = df.groupby(["Contract", TARGET_COL]).size().reset_index(name="Count")
            fig_contract = px.bar(
                contract_df,
                x="Contract",
                y="Count",
                color=TARGET_COL,
                barmode="group",
                title="Contract Distribution by Churn",
                color_discrete_map={"No": "#10B981", "Yes": "#EF4444"},
                template="plotly_white",
            )
            st.plotly_chart(fig_contract, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        if "MonthlyCharges" in df.columns:
            fig_mc = px.histogram(
                df,
                x="MonthlyCharges",
                color=TARGET_COL if TARGET_COL in df.columns else None,
                nbins=35,
                barmode="overlay",
                title="Monthly Charges Distribution",
                color_discrete_map={"No": "#3B82F6", "Yes": "#F97316"},
                template="plotly_white",
            )
            st.plotly_chart(fig_mc, use_container_width=True)

    with col_d:
        if "tenure" in df.columns:
            fig_ten = px.histogram(
                df,
                x="tenure",
                color=TARGET_COL if TARGET_COL in df.columns else None,
                nbins=36,
                barmode="overlay",
                title="Customer Tenure Distribution (Months)",
                color_discrete_map={"No": "#22C55E", "Yes": "#EC4899"},
                template="plotly_white",
            )
            st.plotly_chart(fig_ten, use_container_width=True)

    if eval_report and eval_report.get("models"):
        st.subheader("Model Comparison")
        comp_rows = []
        for m_name, m_data in eval_report["models"].items():
            for metric_k, metric_v in m_data["metrics"].items():
                comp_rows.append(
                    {"Model": m_name, "Metric": metric_k.upper(), "Score": metric_v or 0.0}
                )
        comp_df = pd.DataFrame(comp_rows)
        fig_comp = px.bar(
            comp_df,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            title="Trained Model Metrics Comparison",
            template="plotly_white",
            range_y=[0, 1.05],
        )
        st.plotly_chart(fig_comp, use_container_width=True)


# ==============================================================================
# 2. DATASET EXPLORER
# ==============================================================================
elif page == "Dataset Explorer":
    st.subheader("Dataset Explorer & Ingestion")

    col_up, col_dl = st.columns([2, 1])
    with col_up:
        uploaded = st.file_uploader("Upload Custom Churn CSV (Optional)", type=["csv"])
        if uploaded is not None:
            try:
                up_df = pd.read_csv(uploaded)
                saved_path = save_uploaded_dataset(up_df, filename=uploaded.name)
                st.success(f"Uploaded dataset saved to `{saved_path}` ({len(up_df):,} rows).")
            except Exception as exc:
                st.error(f"Failed to read uploaded CSV: {exc}")

    with col_dl:
        st.write("")
        st.write("")
        if st.button("Re-download Public IBM Dataset", use_container_width=True):
            with st.spinner("Downloading IBM Telco Customer Churn dataset..."):
                path, meta_dl = download_telco_dataset(force=True)
            st.success(f"Loaded dataset from: {meta_dl.get('source_type')} -> `{path}`")

    df = _get_dataset()
    summary = get_dataset_summary(df)
    src_meta = summary["source_metadata"]

    if src_meta.get("is_synthetic"):
        st.warning(
            f"**Dataset Source:** {src_meta.get('source_type')} (This is synthetic demonstration data, NOT real IBM data.)"
        )
    else:
        st.info(
            f"**Dataset Source:** {src_meta.get('source_type')} | **File:** `{src_meta.get('file_path')}`"
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{summary['rows']:,}")
    m2.metric("Columns", f"{summary['columns']}")
    m3.metric("Target Column", str(summary["target_column"]))
    m4.metric("Total Missing Values", f"{summary['total_missing']:,}")

    st.markdown("#### Sample Records")
    st.dataframe(df.head(20), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Column Information")
        col_info = pd.DataFrame(
            {
                "Column": df.columns,
                "Data Type": [str(t) for t in df.dtypes],
                "Non-Null Count": [int(df[c].notna().sum()) for c in df.columns],
                "Unique Values": [int(df[c].nunique(dropna=True)) for c in df.columns],
            }
        )
        st.dataframe(col_info, use_container_width=True, height=380)

    with c2:
        st.markdown("#### Missing Value Summary")
        miss_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Missing Count": [int(df[c].isna().sum()) for c in df.columns],
                "Missing %": [round(float(df[c].isna().mean() * 100), 3) for c in df.columns],
            }
        )
        st.dataframe(miss_df, use_container_width=True, height=380)


# ==============================================================================
# 3. DATA VALIDATION
# ==============================================================================
elif page == "Data Validation":
    st.subheader("Automated Data Validation")
    df = _get_dataset()

    if st.button("Run Data Validation", type="primary"):
        with st.spinner("Running schema, type, range, duplicate, and class distribution checks..."):
            report = validate_dataset(df, save_report=True)
        st.success("Validation report updated.")
    else:
        report = _load_validation_report()
        if report is None:
            report = validate_dataset(df, save_report=True)

    status = report.get("status", "UNKNOWN")
    if status == "PASSED":
        st.success(f"Validation Status: **{status}**")
    elif status == "PASSED_WITH_WARNINGS":
        st.warning(f"Validation Status: **{status}**")
    else:
        st.error(f"Validation Status: **{status}**")

    s = report.get("summary", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Validated Rows", f"{s.get('rows', 0):,}")
    c2.metric("Missing/Blank Values", f"{s.get('total_missing', 0):,}")
    c3.metric("Duplicate Rows", f"{s.get('duplicate_rows', 0):,}")
    c4.metric("Issues / Warnings", f"{s.get('num_issues', 0)} / {s.get('num_warnings', 0)}")

    if report.get("issues"):
        st.error("**Blocking Issues Detected:**\n" + "\n".join(f"- {i}" for i in report["issues"]))
    if report.get("warnings"):
        st.warning("**Warnings:**\n" + "\n".join(f"- {w}" for w in report["warnings"]))

    st.markdown("#### Detailed Check Results")
    checks = report.get("checks", {})
    check_rows = []
    for chk_name, chk_val in checks.items():
        if isinstance(chk_val, dict) and "passed" in chk_val:
            check_rows.append(
                {
                    "Check": chk_name.replace("_", " ").title(),
                    "Passed": "Yes" if chk_val["passed"] else "No",
                    "Details": json.dumps({k: v for k, v in chk_val.items() if k != "passed"}),
                }
            )
    st.dataframe(pd.DataFrame(check_rows), use_container_width=True)

    if "class_distribution" in checks and checks["class_distribution"]:
        st.markdown("#### Target Class Distribution")
        cd = checks["class_distribution"]
        cd_df = pd.DataFrame(
            {
                "Class": list(cd.get("counts", {}).keys()),
                "Count": list(cd.get("counts", {}).values()),
                "Percentage (%)": list(cd.get("percentages", {}).values()),
            }
        )
        st.dataframe(cd_df, use_container_width=True)


# ==============================================================================
# 4. DATA PREPROCESSING
# ==============================================================================
elif page == "Data Preprocessing":
    st.subheader("Data Preprocessing & Feature Engineering")
    st.caption(
        "Stratified train/test split is performed BEFORE fitting imputers, scalers, encoders, and feature selectors to prevent data leakage."
    )

    test_size = st.slider("Test Split Ratio", min_value=0.1, max_value=0.35, value=0.2, step=0.05)
    percentile = st.slider("Feature Selection Percentile (SelectPercentile - f_classif)", 50, 100, 90, 5)

    if st.button("Run Preprocessing Pipeline", type="primary"):
        df = _get_dataset()
        with st.spinner("Splitting data, engineering features, and fitting preprocessing pipeline..."):
            prep_res = prepare_and_split_data(
                df, test_size=test_size, selection_percentile=percentile, save_outputs=True
            )
        st.success("Preprocessing complete! Saved `train_processed.csv`, `test_processed.csv`, `reference_data.csv`, and `preprocessing_pipeline.joblib`.")
        prep_summary = prep_res["summary"]
    else:
        prep_summary = _load_preprocessing_summary()

    if prep_summary:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Train Rows", f"{prep_summary['train_rows']:,}")
        c2.metric("Test Rows", f"{prep_summary['test_rows']:,}")
        c3.metric("Selected Features", f"{prep_summary['selected_feature_count']}")
        c4.metric(
            "Train / Test Churn Rate",
            f"{prep_summary['train_churn_rate']*100:.1f}% / {prep_summary['test_churn_rate']*100:.1f}%",
        )

        st.markdown("#### Selected Features After Engineering & Selection")
        st.write(prep_summary.get("selected_features", []))

        train_proc_path = DATA_PROCESSED_DIR / "train_processed.csv"
        if train_proc_path.exists():
            st.markdown("#### Processed Training Data Preview")
            st.dataframe(pd.read_csv(train_proc_path).head(15), use_container_width=True)
    else:
        st.info("Click **Run Preprocessing Pipeline** to generate processed and reference datasets.")


# ==============================================================================
# 5. MODEL TRAINING
# ==============================================================================
elif page == "Model Training":
    st.subheader("Model Training & MLflow Tracking")
    st.markdown(
        "Trains **Logistic Regression**, **Random Forest**, and **XGBoost** (with class-imbalance weighting), "
        "selects the best algorithm by **F1-score**, saves Joblib artifacts, logs experiments to **MLflow**, "
        "and safely updates the **Model Registry**."
    )

    if st.button("Train Models", type="primary"):
        df = _get_dataset()
        prog = st.progress(0.0, text="Validating and preprocessing dataset...")
        val_rep = validate_dataset(df, save_report=True)
        if val_rep["status"] == "FAILED":
            st.error(f"Validation failed: {val_rep['issues']}")
        else:
            prog.progress(0.2, text="Running leakage-free stratified preprocessing...")
            prep_res = prepare_and_split_data(df, save_outputs=True)

            def _cb(msg: str, frac: float) -> None:
                prog.progress(min(0.2 + 0.8 * frac, 1.0), text=msg)

            train_res = train_and_log_models(
                X_train=prep_res["X_train"],
                X_test=prep_res["X_test"],
                y_train=prep_res["y_train"],
                y_test=prep_res["y_test"],
                progress_callback=_cb,
                auto_register=True,
            )
            st.success(
                f"Training finished! Best model: **{train_res['best_model_name']}** "
                f"(F1={train_res['best_metrics']['f1_score']:.4f}). "
                f"Registry: {train_res['registry_entry']['version']} "
                f"({'Promoted to Active' if train_res['promoted'] else 'Kept Archived'})."
            )

    eval_report = load_evaluation_report()
    if eval_report and eval_report.get("models"):
        st.markdown("#### Latest Training Comparison")
        rows = []
        for m_name, m_val in eval_report["models"].items():
            row = {"Algorithm": m_name, **m_val["metrics"], "Best": m_name == eval_report.get("best_model")}
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ==============================================================================
# 6. MODEL EVALUATION
# ==============================================================================
elif page == "Model Evaluation":
    st.subheader("Model Evaluation & Diagnostics")
    eval_report = load_evaluation_report()

    if not eval_report or not eval_report.get("models"):
        st.info("No evaluation results found yet. Train models first.")
    else:
        models_dict = eval_report["models"]
        rows = [{"Model": k, **v["metrics"]} for k, v in models_dict.items()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        selected_model = st.selectbox("Select Model for Detailed Inspection", list(models_dict.keys()))
        m_eval = models_dict[selected_model]

        c1, c2 = st.columns(2)
        with c1:
            cm = np.array(m_eval["confusion_matrix"])
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Predicted No Churn", "Predicted Churn"],
                y=["Actual No Churn", "Actual Churn"],
                color_continuous_scale="Blues",
                title=f"Confusion Matrix — {selected_model}",
                template="plotly_white",
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        with c2:
            fig_roc = go.Figure()
            for m_name, ev in models_dict.items():
                roc = ev.get("roc_curve")
                if roc:
                    fig_roc.add_trace(
                        go.Scatter(
                            x=roc["fpr"],
                            y=roc["tpr"],
                            mode="lines",
                            name=f"{m_name} (AUC={roc['auc']:.4f})",
                        )
                    )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    line=dict(dash="dash", color="gray"),
                    name="Random Baseline",
                )
            )
            fig_roc.update_layout(
                title="ROC Curve Comparison",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                template="plotly_white",
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        st.markdown(f"#### Classification Report — {selected_model}")
        st.code(m_eval["classification_report_text"], language="text")


# ==============================================================================
# 7. MLFLOW EXPERIMENTS
# ==============================================================================
elif page == "MLflow Experiments":
    st.subheader("MLflow Experiment Tracking")
    st.caption(f"Local MLflow Tracking Store: `{MLRUNS_DIR}`")

    exp_choice = st.selectbox(
        "Experiment",
        ["Customer_Churn_Prediction", "Customer_Churn_Retraining"],
    )
    runs_df = get_mlflow_experiments_df(experiment_name=exp_choice)
    if runs_df.empty:
        st.info(f"No runs logged yet under experiment `{exp_choice}`.")
    else:
        display_cols = [
            c
            for c in runs_df.columns
            if c.startswith("metrics.") or c.startswith("params.model") or c in {"run_id", "status", "start_time", "model_name", "timestamp"}
        ]
        st.dataframe(runs_df[display_cols] if display_cols else runs_df, use_container_width=True)

        st.markdown("To open the full MLflow Web UI locally, run:")
        st.code(f"mlflow ui --backend-store-uri sqlite:///{(MLRUNS_DIR / 'mlflow.db').resolve().as_posix()}", language="powershell")


# ==============================================================================
# 8. MODEL REGISTRY
# ==============================================================================
elif page == "Model Registry":
    st.subheader("Model Registry & Version Management")

    active_entry = get_active_model_entry()
    if active_entry:
        st.success(
            f"**Active Production Model:** `{active_entry['version']}` — **{active_entry['model_name']}** | "
            f"F1: `{active_entry['metrics'].get('f1_score')}` | "
            f"ROC-AUC: `{active_entry['metrics'].get('roc_auc')}` | "
            f"Trained: `{active_entry['timestamp']}`"
        )

    versions = list_model_versions()
    if not versions:
        st.info("No registered model versions yet.")
    else:
        rows = []
        for v in versions:
            rows.append(
                {
                    "Version": v["version"],
                    "Status": v["status"].upper(),
                    "Algorithm": v["model_name"],
                    "Accuracy": v["metrics"].get("accuracy"),
                    "Precision": v["metrics"].get("precision"),
                    "Recall": v["metrics"].get("recall"),
                    "F1-Score": v["metrics"].get("f1_score"),
                    "ROC-AUC": v["metrics"].get("roc_auc"),
                    "Timestamp": v["timestamp"],
                    "Artifact": Path(v["artifact_path"]).name,
                    "Notes": v.get("promotion_reason", ""),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        st.markdown("#### Safe Model Promotion")
        version_options = [v["version"] for v in versions]
        target_ver = st.selectbox("Select Version to Promote", version_options)
        allow_override = st.checkbox(
            "Override safety check (allow promoting a lower-F1 model manually)", value=False
        )
        if st.button("Promote Selected Version"):
            ok, msg = promote_model_version(target_ver, allow_downgrade=allow_override)
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)


# ==============================================================================
# 9. CUSTOMER CHURN PREDICTION
# ==============================================================================
elif page == "Customer Churn Prediction":
    st.subheader("Real-Time Customer Churn Prediction")

    active_entry = get_active_model_entry()
    if not active_entry:
        st.warning("No active model found. Please train a model in **Model Training** first.")
    else:
        tab_single, tab_batch = st.tabs(["Single Customer Prediction", "Batch CSV Prediction"])

        with tab_single:
            with st.form("churn_prediction_form"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    gender = st.selectbox("Gender", ["Female", "Male"])
                    senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
                    partner = st.selectbox("Partner", ["Yes", "No"])
                    dependents = st.selectbox("Dependents", ["No", "Yes"])
                    tenure = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=6)
                    phone = st.selectbox("Phone Service", ["Yes", "No"])
                    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])

                with c2:
                    internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
                    online_sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
                    online_bkp = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
                    dev_prot = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
                    tech_sup = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
                    stream_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
                    stream_mov = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

                with c3:
                    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
                    payment = st.selectbox(
                        "Payment Method",
                        [
                            "Electronic check",
                            "Mailed check",
                            "Bank transfer (automatic)",
                            "Credit card (automatic)",
                        ],
                    )
                    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=85.5, step=1.0)
                    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=20000.0, value=513.0, step=10.0)

                submitted = st.form_submit_button("Predict Churn", type="primary")

            if submitted:
                payload = {
                    "gender": gender,
                    "SeniorCitizen": senior,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet,
                    "OnlineSecurity": online_sec,
                    "OnlineBackup": online_bkp,
                    "DeviceProtection": dev_prot,
                    "TechSupport": tech_sup,
                    "StreamingTV": stream_tv,
                    "StreamingMovies": stream_mov,
                    "Contract": contract,
                    "PaperlessBilling": paperless,
                    "PaymentMethod": payment,
                    "MonthlyCharges": monthly_charges,
                    "TotalCharges": total_charges,
                }
                result = predict_single_customer(payload, log_result=True)

                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Prediction", result["prediction_label"])
                r2.metric("Churn Probability", f"{result['churn_probability'] * 100:.2f}%")
                r3.metric("Risk Classification", result["risk_level"])
                r4.metric("Model Used", f"{result['model_version']} ({result['model_name']})")

                if result["prediction_label"] == "Churn":
                    st.error(f"High attention needed: Customer predicted to **CHURN** ({result['risk_level']}).")
                else:
                    st.success(f"Customer predicted **NO CHURN** ({result['risk_level']}).")

                st.markdown("#### Prediction Explanation")
                for reason in result["explanation"]:
                    st.write(f"- {reason}")

        with tab_batch:
            batch_file = st.file_uploader("Upload Customer CSV for Batch Scoring", type=["csv"], key="batch_pred")
            if batch_file is not None and st.button("Run Batch Prediction"):
                b_df = pd.read_csv(batch_file)
                scored_df = predict_batch(b_df, log_result=True)
                st.success(f"Scored and logged {len(scored_df):,} records.")
                st.dataframe(scored_df.head(30), use_container_width=True)


# ==============================================================================
# 10. MODEL MONITORING
# ==============================================================================
elif page == "Model Monitoring":
    st.subheader("Lightweight Statistical Model & Drift Monitoring")
    st.info(
        "**Scope Note:** This is local statistical monitoring comparing saved training reference data "
        "(`data/reference/reference_data.csv`) against logged predictions or uploaded batch data — "
        "it is not connected to a live external streaming pipeline."
    )

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        run_on_logs = st.button("Analyze Logged Predictions", type="primary", use_container_width=True)
    with col_m2:
        demo_batch_btn = st.button("Score & Monitor Sample Current Batch (100 Test Rows)", use_container_width=True)
    with col_m3:
        mon_upload = st.file_uploader("Or Upload Current Batch CSV", type=["csv"], key="mon_up")

    mon_report = None
    if demo_batch_btn:
        raw_df = _get_dataset()
        sample_batch = raw_df.sample(n=min(100, len(raw_df)), random_state=99)
        predict_batch(sample_batch, log_result=True)
        mon_report = run_monitoring()
    elif mon_upload is not None:
        up_cur = pd.read_csv(mon_upload)
        mon_report = run_monitoring(current_df=up_cur)
    elif run_on_logs:
        mon_report = run_monitoring()
    else:
        mon_report = load_monitoring_report()

    if not mon_report or mon_report.get("status") == "NO_CURRENT_DATA":
        st.warning("No logged predictions available yet. Make predictions or click **Score & Monitor Sample Current Batch**.")
    else:
        diag = mon_report.get("drift_vs_degradation", {})
        if mon_report.get("status") == "ALERT":
            st.warning(f"**Monitoring Alert:** {diag.get('summary')}")
        else:
            st.success(f"**Monitoring Healthy:** {diag.get('summary')}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Current Predictions", f"{mon_report.get('total_predictions', 0):,}")
        m2.metric("Reference Samples", f"{mon_report.get('reference_samples', 0):,}")
        m3.metric("Input Data Drift", "YES" if diag.get("data_drift_detected") else "NO")
        m4.metric("Performance Degradation", "YES" if diag.get("performance_degradation_detected") else "NO")

        pred_dist = mon_report.get("prediction_distribution", {})
        if pred_dist.get("counts"):
            c1, c2 = st.columns(2)
            with c1:
                p_df = pd.DataFrame(
                    {
                        "Prediction": list(pred_dist["counts"].keys()),
                        "Count": list(pred_dist["counts"].values()),
                    }
                )
                st.plotly_chart(
                    px.pie(p_df, names="Prediction", values="Count", title="Prediction Distribution", template="plotly_white"),
                    use_container_width=True,
                )
            with c2:
                if pred_dist.get("risk_levels"):
                    r_df = pd.DataFrame(
                        {
                            "Risk Tier": list(pred_dist["risk_levels"].keys()),
                            "Count": list(pred_dist["risk_levels"].values()),
                        }
                    )
                    st.plotly_chart(
                        px.bar(r_df, x="Risk Tier", y="Count", title="Risk Tier Distribution", template="plotly_white"),
                        use_container_width=True,
                    )

        st.markdown("#### Numerical Data Drift (Kolmogorov-Smirnov Test, α = 0.05)")
        num_drift = mon_report.get("numerical_drift", {})
        if num_drift:
            nd_rows = [{"Feature": k, **v} for k, v in num_drift.items()]
            st.dataframe(pd.DataFrame(nd_rows), use_container_width=True)

        st.markdown("#### Categorical Distribution Shifts")
        cat_drift = mon_report.get("categorical_drift", {})
        if cat_drift:
            cd_rows = [
                {
                    "Feature": k,
                    "p_value": v.get("p_value"),
                    "Max Proportion Shift": v.get("max_proportion_shift"),
                    "Drift Detected": v.get("drift_detected"),
                }
                for k, v in cat_drift.items()
            ]
            st.dataframe(pd.DataFrame(cd_rows), use_container_width=True)

        st.markdown("#### Missing Value Monitoring")
        miss_mon = mon_report.get("missing_value_monitoring", {})
        if miss_mon:
            st.dataframe(
                pd.DataFrame([{"Column": k, **v} for k, v in miss_mon.items()]),
                use_container_width=True,
            )
        else:
            st.write("No missing values observed in monitored features.")

        gt = mon_report.get("ground_truth_performance")
        st.markdown("#### Ground-Truth Model Performance (Data Drift vs. Concept/Performance Degradation)")
        if gt and "current_metrics" in gt:
            g1, g2, g3, g4 = st.columns(4)
            g1.metric("Labeled Samples", gt["labeled_samples"])
            g2.metric("Current F1", f"{gt['current_metrics']['f1_score']:.4f}")
            g3.metric("Baseline Active F1", f"{gt['baseline_f1']:.4f}" if gt.get("baseline_f1") is not None else "N/A")
            g4.metric("F1 Delta", f"{gt['f1_delta']:+.4f}" if gt.get("f1_delta") is not None else "N/A")
        else:
            st.caption("No ground-truth labels attached yet. Upload a labeled CSV or run batch scoring on labeled rows to evaluate post-deployment accuracy.")


# ==============================================================================
# 11. MODEL RETRAINING
# ==============================================================================
elif page == "Model Retraining":
    st.subheader("Automated Safe Model Retraining")
    st.markdown(
        "Retrains candidate models on updated labeled data, compares against the current active model, "
        "saves a new version, and **promotes ONLY if the new model meets/beats evaluation criteria**."
    )

    min_imp = st.number_input(
        "Minimum F1 Improvement Required for Promotion",
        min_value=0.0,
        max_value=0.2,
        value=0.0,
        step=0.005,
        format="%.4f",
    )
    retrain_upload = st.file_uploader(
        "Upload Additional Labeled Records CSV (Optional — must contain 'Churn')",
        type=["csv"],
        key="retrain_csv",
    )

    if st.button("Retrain Model", type="primary"):
        new_df = pd.read_csv(retrain_upload) if retrain_upload is not None else None
        prog = st.progress(0.0, text="Starting retraining pipeline...")

        def _rt_cb(msg: str, frac: float) -> None:
            prog.progress(frac, text=msg)

        try:
            rt_res = retrain_models(
                new_labeled_df=new_df,
                min_f1_improvement=float(min_imp),
                progress_callback=_rt_cb,
            )
            if rt_res["promoted"]:
                st.success(f"**Retraining Promoted {rt_res['new_version']}!** {rt_res['decision_reason']}")
            else:
                st.warning(f"**Existing Active Model Preserved!** {rt_res['decision_reason']}")

            c1, c2, c3 = st.columns(3)
            c1.metric("Candidate Version", f"{rt_res['new_version']} ({rt_res['candidate_model']})")
            c2.metric("Candidate F1-Score", f"{rt_res['candidate_metrics']['f1_score']:.4f}")
            prev_f1 = (rt_res.get("previous_active_metrics") or {}).get("f1_score")
            c3.metric("Previous Active F1", f"{prev_f1:.4f}" if prev_f1 is not None else "N/A")
        except Exception as exc:
            st.error(f"Retraining failed: {exc}")

    history = load_retraining_history()
    if history:
        st.markdown("#### Retraining History")
        hist_rows = [
            {
                "Timestamp": h["timestamp"],
                "New Version": h["new_version"],
                "Candidate Model": h["candidate_model"],
                "Candidate F1": h["candidate_metrics"].get("f1_score"),
                "Prev Active": h.get("previous_active_version"),
                "Promoted": h["promoted"],
                "Decision": h["decision_reason"],
            }
            for h in history
        ]
        st.dataframe(pd.DataFrame(hist_rows), use_container_width=True)


# ==============================================================================
# 12. ABOUT PROJECT
# ==============================================================================
elif page == "About Project":
    st.subheader("About This Project")
    st.markdown(
        """
        ### End-to-End MLOps Lifecycle for Customer Churn Prediction Using Streamlit

        This project demonstrates a complete, beginner-friendly, production-inspired MLOps workflow built with Python, Scikit-learn, MLflow, Joblib, Plotly, Pytest, and Streamlit.

        #### MLOps Pipeline Stages
        1. **Data Collection**: Downloads and preserves the public IBM Telco Customer Churn dataset (`data/raw/`).
        2. **Data Validation**: Checks missing values, blank strings, duplicates, data types, numerical bounds, categorical validity, and class balance.
        3. **Preprocessing & Feature Engineering**: Performs stratified train/test splitting *before* fitting transformations to prevent data leakage, creates domain features (`AvgMonthlySpend`, `ChargeRatio`, `TenureGroup`, `TotalServices`, etc.), scales/encodes features, and selects high-signal features.
        4. **Model Training & Comparison**: Trains Logistic Regression, Random Forest, and XGBoost with class imbalance handling, selecting the winner by F1-score.
        5. **Evaluation & Experiment Tracking**: Computes Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrices, and ROC curves, logged to local MLflow (`mlruns/`).
        6. **Model Registry & Versioning**: Tracks immutable versioned model artifacts (`v1`, `v2`, ...) with safe promotion guards that block worse models from replacing active production models.
        7. **Inference & Monitoring**: Serves real-time predictions with risk tiers and explanations, logs predictions, and runs Kolmogorov-Smirnov / Chi-square drift checks plus ground-truth evaluation.
        8. **Automated Safe Retraining**: Retrains on updated labeled datasets and promotes a new version only when evaluation criteria are satisfied.
        """
    )
