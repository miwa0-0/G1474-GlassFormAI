"""End-to-end baseline training and evaluation pipeline for GlassFormAI."""
import warnings

warnings.filterwarnings(
    "ignore",
    message=".*sklearn.utils.parallel.*"
)
import json

from src.classification import train_and_evaluate_classifiers
from src.config import RESULTS_DIR
from src.data_cleaning import (
        load_and_clean_classification_data,
        load_and_clean_regression_data,
        make_classification_split,
        make_regression_split,
        )
from src.evaluation import (
        plot_confusion_matrix,
        plot_feature_importances,
        plot_regression_predictions,
        plot_roc_curves,
        )
from src.feature_engineering import (
        engineer_classification_features,
        engineer_regression_features,
        )
from src.feature_selection import select_top_features
from src.regression import train_and_evaluate_regressors


def run_classification_pipeline() -> dict:
    """Run the GFA binary classification baseline on dataset_01.csv."""
    print("\n=== [1/2] GFA Classification Pipeline (dataset_01.csv) ===")
    X, y, _ = load_and_clean_classification_data()
    print(f"Loaded {len(X)} alloys | Positive (GFA=1): {int(y.sum())} | Negative (GFA=0): {int((y == 0).sum())}")

    X_train, X_test, y_train, y_test = make_classification_split(X, y, save=True)
    X_train = engineer_classification_features(X_train)
    X_test = engineer_classification_features(X_test)

    X_train_sel, X_test_sel, selected_features, importance_df = select_top_features(
            X_train, y_train, X_test, task="classification"
            )
    print(f"Selected {len(selected_features)} features (from {X_train.shape[1]})")

    results_df, trained_models, best_name = train_and_evaluate_classifiers(
            X_train_sel, y_train, X_test_sel, y_test
            )
    print("\nClassification Results (sorted by 5-fold CV ROC-AUC):")
    print(results_df.to_string(index=False))

    plot_roc_curves(trained_models, X_test_sel, y_test)
    plot_confusion_matrix(trained_models[best_name], X_test_sel, y_test, best_name)
    plot_feature_importances(importance_df, top_n=15)

    return {
            "best_model": best_name,
            "num_features": len(selected_features),
            "metrics": results_df.to_dict(orient="records"),
            }


def run_regression_pipeline() -> dict:
    print("\n=== Regression Pipeline (dataset_02.csv) ===")

    df_reg = load_and_clean_regression_data()

    X_reg = engineer_regression_features(df_reg)

    targets = {
            "dmax": df_reg["dmax"],
            "tx": df_reg["tx"],
            "tg": df_reg["tg"],
            "tl": df_reg["tl"],
            }

    all_results = {}

    for target_name, y_reg in targets.items():

        print(f"\nTraining regression model for {target_name.upper()}")

        valid_rows = y_reg.notna()

        X_target = X_reg.loc[valid_rows]
        y_target = y_reg.loc[valid_rows]

        print(f"Valid samples: {len(y_target)}")

        X_train, X_test, y_train, y_test = make_regression_split(
                X_target, y_target, save=True
                )

        results_df, trained_models, best_name = train_and_evaluate_regressors(
                X_train,
                y_train,
                X_test,
                y_test,
                target_name=target_name,
                )

        print(results_df.to_string(index=False))

        plot_regression_predictions(
                trained_models[best_name],
                X_test,
                y_test,
                best_name,
                target_name=target_name,
                )

        all_results[target_name] = {
                "best_model": best_name,
                "num_features": X_train.shape[1],
                "metrics": results_df.to_dict(orient="records"),
                }

    return all_results

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
            "classification": run_classification_pipeline(),
            "regression": run_regression_pipeline(),
            }
    summary_path = RESULTS_DIR / "baseline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone! Baseline summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
