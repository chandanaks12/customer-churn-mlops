"""Scikit-learn preprocessing pipeline and train/test splitting without leakage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectPercentile, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import (
    ARTIFACTS_REPORTS_DIR,
    DATA_PROCESSED_DIR,
    DATA_REFERENCE_DIR,
    ID_COL,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    TARGET_COL,
    ensure_directories,
)
from src.feature_engineering import ChurnFeatureEngineer


def encode_target(y: pd.Series) -> pd.Series:
    """Encode binary churn target values into 0 (No) and 1 (Yes)."""
    mapping = {
        "yes": 1,
        "1": 1,
        "true": 1,
        "no": 0,
        "0": 0,
        "false": 0,
    }
    encoded = y.astype(str).str.strip().str.lower().map(mapping)
    if encoded.isna().any():
        bad_vals = y[encoded.isna()].unique().tolist()
        raise ValueError(f"Unsupported target values encountered: {bad_vals}")
    return encoded.astype(int)


def infer_feature_types(df_engineered: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Identify numeric and categorical columns after feature engineering."""
    numeric_cols = df_engineered.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df_engineered.columns if c not in numeric_cols]
    return numeric_cols, categorical_cols


def build_preprocessing_pipeline(
    numeric_cols: List[str],
    categorical_cols: List[str],
    selection_percentile: int = 90,
) -> Pipeline:
    """Build reusable Scikit-learn preprocessing + feature selection pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_transformer, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_transformer, categorical_cols))

    column_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )

    pipeline = Pipeline(
        steps=[
            ("feature_engineer", ChurnFeatureEngineer(id_col=ID_COL)),
            ("preprocessor", column_transformer),
            ("variance_filter", VarianceThreshold(threshold=0.0)),
            ("feature_selector", SelectPercentile(score_func=f_classif, percentile=selection_percentile)),
        ]
    )
    return pipeline


def get_selected_feature_names(pipeline: Pipeline) -> List[str]:
    """Extract final selected feature names from a fitted preprocessing pipeline."""
    ct = pipeline.named_steps["preprocessor"]
    names = ct.get_feature_names_out()
    if "variance_filter" in pipeline.named_steps:
        mask_var = pipeline.named_steps["variance_filter"].get_support()
        names = names[mask_var]
    if "feature_selector" in pipeline.named_steps:
        mask_sel = pipeline.named_steps["feature_selector"].get_support()
        names = names[mask_sel]
    return [str(n) for n in names]


def prepare_and_split_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
    selection_percentile: int = 90,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """Split raw data with stratification, fit preprocessing on train only, and save artifacts."""
    ensure_directories()

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    clean_df = df.dropna(subset=[target_col]).copy()
    if clean_df.empty:
        raise ValueError("Dataset has no valid labeled rows after dropping missing targets.")

    y = encode_target(clean_df[target_col])
    X = clean_df.drop(columns=[target_col])

    # Stratified split BEFORE fitting any transformation to prevent data leakage
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # Preview engineered columns on X_train_raw only to configure ColumnTransformer column lists
    engineer = ChurnFeatureEngineer(id_col=ID_COL)
    X_train_eng = engineer.fit_transform(X_train_raw)
    numeric_cols, categorical_cols = infer_feature_types(X_train_eng)

    pipeline = build_preprocessing_pipeline(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        selection_percentile=selection_percentile,
    )

    X_train_proc = pipeline.fit_transform(X_train_raw, y_train)
    X_test_proc = pipeline.transform(X_test_raw)
    selected_features = get_selected_feature_names(pipeline)

    train_df_proc = pd.DataFrame(X_train_proc, columns=selected_features)
    train_df_proc[target_col] = y_train.to_numpy()

    test_df_proc = pd.DataFrame(X_test_proc, columns=selected_features)
    test_df_proc[target_col] = y_test.to_numpy()

    summary = {
        "train_rows": int(len(X_train_raw)),
        "test_rows": int(len(X_test_raw)),
        "raw_feature_count": int(X.shape[1]),
        "engineered_numeric_features": numeric_cols,
        "engineered_categorical_features": categorical_cols,
        "selected_feature_count": int(len(selected_features)),
        "selected_features": selected_features,
        "train_churn_rate": round(float(y_train.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "test_size": test_size,
        "random_state": random_state,
    }

    if save_outputs:
        # Save reference data (training raw split + target) for monitoring drift
        ref_df = X_train_raw.copy()
        ref_df[target_col] = clean_df.loc[X_train_raw.index, target_col].values
        ref_df.to_csv(DATA_REFERENCE_DIR / "reference_data.csv", index=False)

        # Save processed splits
        train_df_proc.to_csv(DATA_PROCESSED_DIR / "train_processed.csv", index=False)
        test_df_proc.to_csv(DATA_PROCESSED_DIR / "test_processed.csv", index=False)

        # Save fitted preprocessing pipeline
        joblib.dump(pipeline, PREPROCESSOR_PATH)

        # Save preprocessing summary
        (ARTIFACTS_REPORTS_DIR / "preprocessing_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    return {
        "X_train": X_train_proc,
        "X_test": X_test_proc,
        "y_train": y_train.to_numpy(),
        "y_test": y_test.to_numpy(),
        "X_train_raw": X_train_raw,
        "X_test_raw": X_test_raw,
        "pipeline": pipeline,
        "selected_features": selected_features,
        "summary": summary,
    }


def load_preprocessing_pipeline(path: Path = PREPROCESSOR_PATH) -> Pipeline:
    """Load the persisted Scikit-learn preprocessing pipeline."""
    if not path.exists():
        raise FileNotFoundError(f"Preprocessing pipeline not found at {path}")
    return joblib.load(path)
