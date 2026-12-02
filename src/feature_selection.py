"""Feature selection utilities (variance, correlation, and tree-importance ranking).

All selection steps are fit strictly on training data to prevent data leakage.
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold

from src.config import (
    CORRELATION_THRESHOLD,
    RANDOM_STATE,
    RESULTS_DIR,
    TOP_K_FEATURES,
    VARIANCE_THRESHOLD,
)


def remove_low_variance_and_correlated(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    var_threshold: float = VARIANCE_THRESHOLD,
    corr_threshold: float = CORRELATION_THRESHOLD,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Drop near-constant and highly collinear features using X_train statistics only."""
    vt = VarianceThreshold(threshold=var_threshold)
    vt.fit(X_train)
    cols_after_var = X_train.columns[vt.get_support()].tolist()

    X_tr = X_train[cols_after_var].copy()
    X_te = X_test[cols_after_var].copy()

    # Prune upper triangle of absolute correlation matrix
    corr_matrix = X_tr.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > corr_threshold)]

    selected_cols = [c for c in cols_after_var if c not in to_drop]
    return X_tr[selected_cols], X_te[selected_cols], selected_cols


def select_top_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    task: str = "classification",
    top_k: int = TOP_K_FEATURES,
    save_report: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], pd.DataFrame]:
    """Filter features by variance/correlation, then rank by RandomForest importance."""
    X_tr, X_te, filtered_cols = remove_low_variance_and_correlated(X_train, X_test)

    if task == "classification":
        estimator = RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        )
    else:
        estimator = RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        )

    estimator.fit(X_tr, y_train)
    importance_df = (
        pd.DataFrame(
            {"feature": filtered_cols, "importance": estimator.feature_importances_}
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    k = min(top_k, len(filtered_cols))
    top_features = importance_df["feature"].head(k).tolist()

    if save_report:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        importance_df.to_csv(
            RESULTS_DIR / f"{task}_feature_importances.csv", index=False
        )

    return X_tr[top_features], X_te[top_features], top_features, importance_df
