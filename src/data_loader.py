"""Data collection and loading utilities for Customer Churn MLOps."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from src import (
    DATA_RAW_DIR,
    DATASET_META_PATH,
    RAW_DATA_PATH,
    TARGET_COL,
    ensure_directories,
)

TELCO_DATASET_URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/Telco-Customer-Churn.csv",
]

EXPECTED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "InternetService",
    "Contract",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]


def _save_dataset_metadata(meta: Dict[str, Any]) -> None:
    """Persist dataset provenance metadata so synthetic vs real data is always explicit."""
    ensure_directories()
    with open(DATASET_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def get_dataset_metadata() -> Dict[str, Any]:
    """Load saved dataset provenance metadata if present."""
    if DATASET_META_PATH.exists():
        with open(DATASET_META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "source_type": "Unknown",
        "is_synthetic": False,
        "file_path": str(RAW_DATA_PATH),
    }


def generate_synthetic_telco_dataset(
    n_samples: int = 2000,
    save_path: Path = DATA_RAW_DIR / "synthetic_telco_churn_demo.csv",
    seed: int = 42,
    save_metadata: bool = True,
) -> Path:
    """Create a clearly labelled synthetic demonstration dataset if public download fails."""
    ensure_directories()
    rng = np.random.default_rng(seed)

    tenure = rng.integers(0, 73, size=n_samples)
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=n_samples, p=[0.55, 0.21, 0.24]
    )
    internet = rng.choice(
        ["Fiber optic", "DSL", "No"], size=n_samples, p=[0.44, 0.34, 0.22]
    )
    phone = rng.choice(["Yes", "No"], size=n_samples, p=[0.9, 0.1])
    senior = rng.choice([0, 1], size=n_samples, p=[0.84, 0.16])
    monthly = np.round(
        np.where(
            internet == "Fiber optic",
            rng.uniform(68, 118, n_samples),
            np.where(internet == "DSL", rng.uniform(35, 80, n_samples), rng.uniform(19, 30, n_samples)),
        ),
        2,
    )
    total = np.round(monthly * np.maximum(tenure, 1) + rng.normal(0, 15, n_samples), 2)
    total = np.maximum(total, 0.0)

    # Realistic churn propensity for synthetic demo only
    logit = (
        -1.2
        + 1.3 * (contract == "Month-to-month")
        - 0.9 * (contract == "Two year")
        + 0.7 * (internet == "Fiber optic")
        - 0.03 * tenure
        + 0.015 * (monthly - 60)
        + 0.35 * senior
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(rng.random(n_samples) < prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "customerID": [f"SYN-{10000 + i}" for i in range(n_samples)],
            "gender": rng.choice(["Male", "Female"], size=n_samples),
            "SeniorCitizen": senior,
            "Partner": rng.choice(["Yes", "No"], size=n_samples),
            "Dependents": rng.choice(["Yes", "No"], size=n_samples, p=[0.3, 0.7]),
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": np.where(phone == "No", "No phone service", rng.choice(["Yes", "No"], n_samples)),
            "InternetService": internet,
            "OnlineSecurity": np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n_samples)),
            "OnlineBackup": np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n_samples)),
            "DeviceProtection": np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n_samples)),
            "TechSupport": np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n_samples)),
            "StreamingTV": np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n_samples)),
            "StreamingMovies": np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n_samples)),
            "Contract": contract,
            "PaperlessBilling": rng.choice(["Yes", "No"], size=n_samples, p=[0.59, 0.41]),
            "PaymentMethod": rng.choice(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                size=n_samples,
                p=[0.34, 0.23, 0.22, 0.21],
            ),
            "MonthlyCharges": monthly,
            "TotalCharges": total.astype(str),
            "Churn": churn,
        }
    )
    # Mimic occasional blank TotalCharges at tenure == 0
    zero_tenure_idx = df.index[df["tenure"] == 0][:5]
    df.loc[zero_tenure_idx, "TotalCharges"] = " "

    df.to_csv(save_path, index=False)
    if save_metadata:
        _save_dataset_metadata(
            {
                "source_type": "Synthetic Demonstration Dataset (Fallback - NOT real IBM data)",
                "is_synthetic": True,
                "url": None,
                "file_path": str(save_path),
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
                "rows": int(len(df)),
                "columns": int(df.shape[1]),
            }
        )
    return save_path


def download_telco_dataset(
    save_path: Path = RAW_DATA_PATH,
    force: bool = False,
    allow_synthetic_fallback: bool = True,
) -> Tuple[Path, Dict[str, Any]]:
    """Download the public IBM Telco Customer Churn CSV and preserve the raw file."""
    ensure_directories()

    if save_path.exists() and not force and save_path.stat().st_size > 1000:
        meta = get_dataset_metadata()
        if not meta.get("file_path") or meta.get("source_type") == "Unknown":
            df_check = pd.read_csv(save_path)
            meta = {
                "source_type": "IBM Telco Customer Churn (Public Dataset)",
                "is_synthetic": False,
                "url": TELCO_DATASET_URLS[0],
                "file_path": str(save_path),
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
                "rows": int(len(df_check)),
                "columns": int(df_check.shape[1]),
            }
            _save_dataset_metadata(meta)
        return save_path, meta

    last_error: Optional[str] = None
    for url in TELCO_DATASET_URLS:
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            content = resp.text
            if "customerID" not in content or "Churn" not in content:
                raise ValueError(f"Downloaded content from {url} does not match expected Telco schema.")

            save_path.write_text(content, encoding="utf-8")
            df_check = pd.read_csv(save_path)
            meta = {
                "source_type": "IBM Telco Customer Churn (Public Dataset)",
                "is_synthetic": False,
                "url": url,
                "file_path": str(save_path),
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
                "rows": int(len(df_check)),
                "columns": int(df_check.shape[1]),
            }
            _save_dataset_metadata(meta)
            return save_path, meta
        except Exception as exc:
            last_error = f"{url}: {exc}"

    if allow_synthetic_fallback:
        synth_path = generate_synthetic_telco_dataset()
        meta = get_dataset_metadata()
        meta["download_error"] = last_error
        _save_dataset_metadata(meta)
        return synth_path, meta

    raise RuntimeError(f"Failed to download IBM Telco dataset: {last_error}")


def load_raw_dataset(
    file_path: Optional[Path | str] = None,
    coerce_total_charges: bool = True,
) -> pd.DataFrame:
    """Load the CSV dataset while keeping the original file on disk untouched."""
    if file_path is None:
        meta = get_dataset_metadata()
        candidate = Path(meta.get("file_path", RAW_DATA_PATH))
        if candidate.exists():
            path = candidate
        elif RAW_DATA_PATH.exists():
            path = RAW_DATA_PATH
        else:
            path, _ = download_telco_dataset()
    else:
        path = Path(file_path)

    df = pd.read_csv(path)
    if coerce_total_charges and "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].astype(str).str.strip().replace("", np.nan),
            errors="coerce",
        )
    return df


def save_uploaded_dataset(uploaded_df: pd.DataFrame, filename: str = "uploaded_churn_data.csv") -> Path:
    """Save an uploaded CSV to data/raw/ and update dataset metadata."""
    ensure_directories()
    safe_name = Path(filename).name
    dest = DATA_RAW_DIR / safe_name
    uploaded_df.to_csv(dest, index=False)
    _save_dataset_metadata(
        {
            "source_type": f"User Uploaded CSV ({safe_name})",
            "is_synthetic": False,
            "url": None,
            "file_path": str(dest),
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "rows": int(len(uploaded_df)),
            "columns": int(uploaded_df.shape[1]),
        }
    )
    return dest


def get_dataset_summary(df: pd.DataFrame, target_col: str = TARGET_COL) -> Dict[str, Any]:
    """Return dimensions, sample records, column dtypes, and missing summary."""
    missing_counts = df.isna().sum()
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "target_column": target_col if target_col in df.columns else None,
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(cnt) for col, cnt in missing_counts.items() if cnt > 0},
        "total_missing": int(missing_counts.sum()),
        "sample_records": df.head(5).to_dict(orient="records"),
        "source_metadata": get_dataset_metadata(),
    }
