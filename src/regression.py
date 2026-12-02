"""Baseline regression models for metallic glass properties (dataset_02.csv).

Teammate upgrade ideas:
- Enrich composition features with MagpieData / atomic descriptors (like dataset_01).
- Tune ExtraTrees / XGBoost / LightGBM hyperparameters.
- Train multi-target regressors for (tx, tg, tl) to compute gamma = tx / (tg + tl).
"""

from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, N_CV_FOLDS, RANDOM_STATE, RESULTS_DIR


def get_baseline_regressors() -> Dict[str, Any]:
    """Return a dictionary of baseline regressors."""
    return {
        "Ridge": Pipeline(
            [("scaler", StandardScaler()), ("reg", Ridge(random_state=RANDOM_STATE))]
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": xgb.XGBRegressor(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def train_and_evaluate_regressors(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target_name: str = "dmax",
) -> Tuple[pd.DataFrame, Dict[str, Any], str]:
    """Run 5-fold CV and held-out test evaluation for all baseline regressors."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cv = KFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"]

    rows = []
    trained_models: Dict[str, Any] = {}

    for name, model in get_baseline_regressors().items():
        cv_res = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

        model.fit(X_train, y_train)
        trained_models[name] = model

        y_pred = model.predict(X_test)
        rows.append(
            {
                "model": name,
                "cv_r2_mean": float(cv_res["test_r2"].mean()),
                "cv_r2_std": float(cv_res["test_r2"].std()),
                "cv_rmse_mean": float(-cv_res["test_neg_root_mean_squared_error"].mean()),
                "cv_mae_mean": float(-cv_res["test_neg_mean_absolute_error"].mean()),
                "test_r2": float(r2_score(y_test, y_pred)),
                "test_rmse": float(root_mean_squared_error(y_test, y_pred)),
                "test_mae": float(mean_absolute_error(y_test, y_pred)),
            }
        )

    results_df = (
        pd.DataFrame(rows).sort_values("cv_r2_mean", ascending=False).reset_index(drop=True)
    )
    best_model_name = results_df.loc[0, "model"]

    joblib.dump(
        trained_models[best_model_name],
        MODELS_DIR / f"best_regressor_{target_name}.joblib",
    )
    results_df.to_csv(RESULTS_DIR / f"regression_{target_name}_metrics.csv", index=False)

    return results_df, trained_models, best_model_name
