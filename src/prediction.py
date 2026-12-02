"""Load trained GlassFormAI models and predict alloy properties."""

import re
import joblib
import numpy as np
import pandas as pd

from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty

from src.config import MODELS_DIR
from src.feature_engineering import (
    build_composition_features,
    engineer_classification_features,
)


class GlassFormPredictor:
    def __init__(self):
        self.classifier = joblib.load(MODELS_DIR / "best_classifier.joblib")

        self.regressors = {
            name: joblib.load(MODELS_DIR / f"best_regressor_{name}.joblib")
            for name in ["tx", "tg", "tl", "dmax"]
        }

        self.magpie = ElementProperty.from_preset("magpie")

    def validate_composition(self, formula):
        formula = str(formula).strip()

        if not formula:
            raise ValueError("Please enter an alloy composition.")

        # Accept formats such as: Al10 Co21 B19 or Al10Co21B19
        formula = formula.replace(" ", "")

        if not re.fullmatch(r"(?:[A-Z][a-z]?\d*(?:\.\d+)?)+", formula):
            raise ValueError(
                "Invalid composition format. Example: Al10Co21B19"
            )

        try:
            composition = Composition(formula)
            if not composition or any(
                amount <= 0 for amount in composition.values()
            ):
                raise ValueError
        except Exception:
            raise ValueError("Invalid composition or unknown element.")

        return formula, composition

    def predict(self, formula):
        formula, composition = self.validate_composition(formula)

        # Classification preprocessing: pymatgen -> Magpie -> engineered features
        magpie_features = self.magpie.featurize(composition)

        X_class = pd.DataFrame(
            [magpie_features],
            columns=self.magpie.feature_labels(),
        )

        X_class = engineer_classification_features(X_class)

        classifier_features = list(self.classifier.feature_names_in_)
        X_class = X_class.reindex(columns=classifier_features, fill_value=0)

        gfa_probability = float(
            self.classifier.predict_proba(X_class)[0][1]
        )

        # Regression preprocessing: same function used during training
        X_reg = build_composition_features(pd.Series([formula]))

        results = {}

        for name, model in self.regressors.items():
            expected_features = list(model.feature_names_in_)
            X_model = X_reg.reindex(
                columns=expected_features,
                fill_value=0,
            )

            results[name.upper()] = float(model.predict(X_model)[0])

        results["GFA_probability"] = gfa_probability
        results["GFA_prediction"] = (
            "Glass-forming" if gfa_probability >= 0.5
            else "Non-glass-forming"
        )

        results["Composition"] = formula

        return results
