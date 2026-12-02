"""Baseline GFA classification models (dataset_01.csv).

Teammate upgrade ideas:
- Tune hyperparameters with Optuna / GridSearchCV / RandomizedSearchCV.
- Build a VotingClassifier or StackingClassifier ensemble from top models.
- Calibrate predicted probabilities (CalibratedClassifierCV).
"""

from typing import Any, Dict, Tuple

import joblib
import lightgbm as lgb
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, N_CV_FOLDS, RANDOM_STATE, RESULTS_DIR


def get_baseline_classifiers() -> Dict[str, Any]:
    """Return a dictionary of baseline binary classifiers for GFA prediction."""
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            verbose=-1,
            n_jobs=-1,
        ),
    }


def train_and_evaluate_classifiers(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, Any], str]:
    """Run 5-fold CV and held-out test evaluation for all baseline classifiers."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["roc_auc", "accuracy", "f1"]

    rows = []
    trained_models: Dict[str, Any] = {}

    for name, model in get_baseline_classifiers().items():
        cv_res = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

        model.fit(X_train, y_train)
        trained_models[name] = model

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": float(cv_res["test_roc_auc"].mean()),
                "cv_roc_auc_std": float(cv_res["test_roc_auc"].std()),
                "cv_accuracy_mean": float(cv_res["test_accuracy"].mean()),
                "cv_f1_mean": float(cv_res["test_f1"].mean()),
                "test_roc_auc": float(roc_auc_score(y_test, y_prob)),
                "test_accuracy": float(accuracy_score(y_test, y_pred)),
                "test_precision": float(precision_score(y_test, y_pred)),
                "test_recall": float(recall_score(y_test, y_pred)),
                "test_f1": float(f1_score(y_test, y_pred)),
            }
        )

    results_df = (
        pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)
    )
    best_model_name = results_df.loc[0, "model"]

    joblib.dump(trained_models[best_model_name], MODELS_DIR / "best_classifier.joblib")
    results_df.to_csv(RESULTS_DIR / "classification_metrics.csv", index=False)

    return results_df, trained_models, best_model_name
