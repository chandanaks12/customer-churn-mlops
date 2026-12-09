"""Automated data validation checks and reporting for Customer Churn MLOps."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src import TARGET_COL, VALIDATION_REPORT_PATH, ensure_directories

ALLOWED_CATEGORIES = {
    "gender": {"Male", "Female"},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
    "Churn": {"Yes", "No", "0", "1", 0, 1},
}

EXPECTED_NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def validate_dataset(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    save_report: bool = True,
    report_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run comprehensive schema, type, missing, duplicate, value, and class checks."""
    ensure_directories()
    report_path = report_path or VALIDATION_REPORT_PATH

    issues: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, Any] = {}

    # 1. Empty dataset check
    is_empty = df is None or df.empty or df.shape[1] == 0
    checks["empty_dataset"] = {"passed": not is_empty, "rows": 0 if df is None else int(df.shape[0]), "columns": 0 if df is None else int(df.shape[1])}
    if is_empty:
        issues.append("Dataset is empty or has zero columns.")
        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "FAILED",
            "issues": issues,
            "warnings": warnings,
            "checks": checks,
            "summary": {"rows": 0, "columns": 0},
        }
        if save_report:
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    # 2. Target column presence
    has_target = target_col in df.columns
    checks["target_column_present"] = {"passed": has_target, "target_column": target_col}
    if not has_target:
        issues.append(f"Missing target column '{target_col}'.")

    # 3. Missing values (including blank strings in object columns)
    missing_summary: Dict[str, int] = {}
    for col in df.columns:
        na_cnt = int(df[col].isna().sum())
        blank_cnt = 0
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            blank_cnt = int(df[col].dropna().astype(str).str.strip().eq("").sum())
        total_col_missing = na_cnt + blank_cnt
        if total_col_missing > 0:
            missing_summary[col] = total_col_missing

    total_missing = sum(missing_summary.values())
    checks["missing_values"] = {
        "passed": total_missing == 0,
        "total_missing": int(total_missing),
        "by_column": missing_summary,
    }
    if total_missing > 0:
        warnings.append(
            f"Found {total_missing} missing/blank values across {len(missing_summary)} column(s): {missing_summary}"
        )
        if has_target and target_col in missing_summary:
            issues.append(f"Target column '{target_col}' contains {missing_summary[target_col]} missing values.")

    # 4. Duplicate records
    dup_rows = int(df.duplicated().sum())
    dup_ids = int(df["customerID"].duplicated().sum()) if "customerID" in df.columns else 0
    checks["duplicate_records"] = {
        "passed": dup_rows == 0 and dup_ids == 0,
        "duplicate_rows": dup_rows,
        "duplicate_customer_ids": dup_ids,
    }
    if dup_rows > 0:
        warnings.append(f"Found {dup_rows} exact duplicate row(s).")
    if dup_ids > 0:
        warnings.append(f"Found {dup_ids} duplicate customerID value(s).")

    # 5. Data type checks
    dtype_issues: Dict[str, str] = {}
    for col in EXPECTED_NUMERIC_COLS:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            dtype_issues[col] = f"Expected numeric dtype, got {df[col].dtype}"
    checks["data_types"] = {
        "passed": len(dtype_issues) == 0,
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "type_issues": dtype_issues,
    }
    if dtype_issues:
        warnings.append(f"Data type conversion needed for: {dtype_issues}")

    # 6. Invalid numerical values (negative or infinite)
    invalid_numeric: Dict[str, int] = {}
    for col in EXPECTED_NUMERIC_COLS:
        if col in df.columns:
            series = pd.to_numeric(
                df[col].astype(str).str.strip().replace("", np.nan), errors="coerce"
            )
            neg_cnt = int((series < 0).sum())
            inf_cnt = int(np.isinf(series.dropna()).sum())
            if neg_cnt + inf_cnt > 0:
                invalid_numeric[col] = neg_cnt + inf_cnt
    checks["invalid_numerical_values"] = {
        "passed": len(invalid_numeric) == 0,
        "invalid_counts": invalid_numeric,
    }
    if invalid_numeric:
        issues.append(f"Invalid negative/infinite numerical values detected: {invalid_numeric}")

    # 7. Invalid categorical values
    invalid_categorical: Dict[str, List[Any]] = {}
    for col, allowed in ALLOWED_CATEGORIES.items():
        if col in df.columns:
            non_null = df[col].dropna()
            # Normalize string comparison while preserving integer 0/1
            unexpected = []
            for val in non_null.unique():
                if val not in allowed and str(val).strip() not in {str(a) for a in allowed}:
                    unexpected.append(str(val))
            if unexpected:
                invalid_categorical[col] = unexpected
    checks["invalid_categorical_values"] = {
        "passed": len(invalid_categorical) == 0,
        "unexpected_values": invalid_categorical,
    }
    if invalid_categorical:
        warnings.append(f"Unexpected categorical values detected: {invalid_categorical}")

    # 8. Class distribution
    class_dist: Dict[str, Any] = {}
    if has_target:
        vc = df[target_col].dropna().astype(str).value_counts()
        total_labeled = int(vc.sum())
        class_dist = {
            "counts": {str(k): int(v) for k, v in vc.items()},
            "percentages": {
                str(k): round(float(v) / total_labeled * 100.0, 2) if total_labeled > 0 else 0.0
                for k, v in vc.items()
            },
            "num_classes": int(len(vc)),
        }
        if len(vc) < 2:
            issues.append(f"Target column '{target_col}' has fewer than 2 classes.")
        else:
            min_pct = min(class_dist["percentages"].values())
            if min_pct < 35.0:
                warnings.append(
                    f"Class imbalance detected (minority class is {min_pct:.2f}%). Stratified split and class weighting recommended."
                )
    checks["class_distribution"] = class_dist

    status = "FAILED" if issues else ("PASSED_WITH_WARNINGS" if warnings else "PASSED")

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "issues": issues,
        "warnings": warnings,
        "checks": checks,
        "summary": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "total_missing": int(total_missing),
            "duplicate_rows": dup_rows,
            "num_issues": len(issues),
            "num_warnings": len(warnings),
        },
    }

    if save_report:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
