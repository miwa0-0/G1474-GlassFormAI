"""Data loading, cleaning, and train/test splitting utilities."""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CLF_DROP_COLS,
    CLF_TARGET_COL,
    DATA_PROCESSED_DIR,
    DATASET_01_PATH,
    DATASET_02_PATH,
    RANDOM_STATE,
    REG_COMPOSITION_COL,
    REG_TARGET_COL,
    REG_THERMAL_COLS,
    TEST_SIZE,
)


def _replace_inf_with_nan(df: pd.DataFrame) -> pd.DataFrame:
    """Replace positive and negative infinity with NaN in numeric columns."""
    num_cols = df.select_dtypes(include=[np.number]).columns
    df = df.copy()
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    return df


def load_and_clean_classification_data(
    filepath: Path = DATASET_01_PATH,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load dataset_01.csv, clean invalid values/duplicates, and return (X, y, df)."""
    df = pd.read_csv(filepath)
    df = _replace_inf_with_nan(df)

    if "Composition" in df.columns:
        df = df.drop_duplicates(subset=["Composition"]).reset_index(drop=True)

    df = df.dropna(subset=[CLF_TARGET_COL]).reset_index(drop=True)

    drop_cols = [c for c in CLF_DROP_COLS if c in df.columns]
    X = df.drop(columns=drop_cols).copy()
    y = df[CLF_TARGET_COL].astype(int).copy()

    # Fill any remaining numeric NaNs with column median
    if X.isnull().any().any():
        X = X.fillna(X.median(numeric_only=True))

    return X, y, df


def load_and_clean_regression_data(
    filepath: Path = DATASET_02_PATH,
) -> pd.DataFrame:
    """Load dataset_02.csv keeping core composition, thermal, and dmax columns.

    Note: The 2,625 polynomial columns in dataset_02.csv are derived from tx, tg, tl.
    We exclude them by default to prevent target leakage when modeling from composition.
    """
    core_cols = [REG_COMPOSITION_COL, *REG_THERMAL_COLS, REG_TARGET_COL]
    df = pd.read_csv(filepath, usecols=core_cols)
    df = _replace_inf_with_nan(df)
    df = df.drop_duplicates(subset=[REG_COMPOSITION_COL]).dropna().reset_index(drop=True)
    return df


def make_classification_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a stratified train/test split and optionally save to data/processed/."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    if save:
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        train_df = X_train.copy()
        train_df[CLF_TARGET_COL] = y_train
        test_df = X_test.copy()
        test_df[CLF_TARGET_COL] = y_test
        train_df.to_csv(DATA_PROCESSED_DIR / "clf_train.csv", index=False)
        test_df.to_csv(DATA_PROCESSED_DIR / "clf_test.csv", index=False)

    return X_train, X_test, y_train, y_test


def make_regression_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a train/test split for regression and optionally save to data/processed/."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    if save:
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        train_df = X_train.copy()
        train_df[y.name or "target"] = y_train
        test_df = X_test.copy()
        test_df[y.name or "target"] = y_test
        train_df.to_csv(DATA_PROCESSED_DIR / "reg_train.csv", index=False)
        test_df.to_csv(DATA_PROCESSED_DIR / "reg_test.csv", index=False)

    return X_train, X_test, y_train, y_test
