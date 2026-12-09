"""Leakage-free row-wise feature engineering for Customer Churn MLOps."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

SERVICE_COLUMNS: List[str] = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create deterministic, row-level domain features and remove ID columns."""

    def __init__(self, id_col: str = "customerID") -> None:
        self.id_col = id_col

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Drop irrelevant identifier column
        if self.id_col in df.columns:
            df = df.drop(columns=[self.id_col])

        # Safely coerce numeric columns
        for col in ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]:
            if col in df.columns:
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.strip().replace("", np.nan),
                    errors="coerce",
                )

        # Average monthly spend and charge ratio
        if "MonthlyCharges" in df.columns and "tenure" in df.columns:
            tenure_safe = df["tenure"].fillna(0).clip(lower=1)
            if "TotalCharges" in df.columns:
                total_filled = df["TotalCharges"].fillna(df["MonthlyCharges"] * tenure_safe)
            else:
                total_filled = df["MonthlyCharges"] * tenure_safe
            df["AvgMonthlySpend"] = (total_filled / tenure_safe).round(4)
            df["ChargeRatio"] = (df["MonthlyCharges"] / (df["AvgMonthlySpend"] + 1e-5)).round(4)

        # Tenure lifecycle group
        if "tenure" in df.columns:
            tenure_vals = df["tenure"].fillna(0)
            df["TenureGroup"] = pd.cut(
                tenure_vals,
                bins=[-1, 12, 24, 48, 1000],
                labels=["0-12m", "13-24m", "25-48m", "49m+"],
            ).astype(str)

        # Total active add-on services
        present_service_cols = [c for c in SERVICE_COLUMNS if c in df.columns]
        if present_service_cols:
            service_count = np.zeros(len(df), dtype=int)
            for col in present_service_cols:
                service_count += (df[col].astype(str).str.strip() == "Yes").astype(int).to_numpy()
            if "InternetService" in df.columns:
                service_count += (df["InternetService"].astype(str).str.strip() != "No").astype(int).to_numpy()
            df["TotalServices"] = service_count

        # High-signal domain indicator flags
        if "InternetService" in df.columns:
            df["HasFiberOptic"] = (df["InternetService"].astype(str).str.strip() == "Fiber optic").astype(int)

        if "Contract" in df.columns:
            df["IsMonthToMonth"] = (df["Contract"].astype(str).str.strip() == "Month-to-month").astype(int)

        if "PaymentMethod" in df.columns:
            df["IsAutoPay"] = (
                df["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False)
            ).astype(int)

        return df
