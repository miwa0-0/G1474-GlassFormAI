
"""Zr-Cu-Ni-Al alloy optimization using NSGA-II."""

import json
import joblib
import numpy as np
import pandas as pd

from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty

from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize

from src.config import MODELS_DIR, RESULTS_DIR
from src.feature_engineering import engineer_classification_features


def compute_gamma(tx, tg, tl):
    """Calculate the glass-forming ability parameter."""
    return tx / (tg + tl + 1e-9)


class AlloyOptimizationProblem(ElementwiseProblem):

    def __init__(self):
        # Decision variables: Cu, Ni, Al (Zr is the balance).
        super().__init__(
            n_var=3,
            n_obj=2,
            n_ieq_constr=1,
            xl=np.array([5.0, 5.0, 5.0]),
            xu=np.array([20.0, 20.0, 10.0]),
        )

        self.elements = ["Zr", "Cu", "Ni", "Al"]

        self.load_models()

    def load_models(self):
        """Load trained regression and classification models."""

        self.tx_model = joblib.load(
            MODELS_DIR / "best_regressor_tx.joblib"
        )

        self.tg_model = joblib.load(
            MODELS_DIR / "best_regressor_tg.joblib"
        )

        self.tl_model = joblib.load(
            MODELS_DIR / "best_regressor_tl.joblib"
        )

        self.classifier = joblib.load(
            MODELS_DIR / "best_classifier.joblib"
        )

        self.regression_features = self.tx_model.feature_names_in_

        self.featurizer = ElementProperty.from_preset("magpie")

    def get_composition(self, x):
        """Convert Cu, Ni, Al variables into a four-element composition."""

        cu, ni, al = x
        zr = 100.0 - cu - ni - al

        return {
            "Zr": zr,
            "Cu": cu,
            "Ni": ni,
            "Al": al,
        }

    def prepare_regression_features(self, composition):
        """Create composition features expected by regression models."""

        formula = "".join(
            f"{element}{fraction:g}"
            for element, fraction in composition.items()
        )

        # Use the same composition feature generation as training.
        from src.feature_engineering import build_composition_features

        features = build_composition_features(
            pd.Series([formula])
        )

        return features.reindex(
            columns=self.regression_features,
            fill_value=0.0,
        )

    def prepare_classifier_features(self, composition):
        """Create Magpie features expected by the classifier."""

        formula = "".join(
            f"{element}{fraction:g}"
            for element, fraction in composition.items()
        )

        parsed = Composition(formula)

        values = self.featurizer.featurize(parsed)
        labels = self.featurizer.feature_labels()

        features = pd.DataFrame([values], columns=labels)

        features = engineer_classification_features(features)

        return features.reindex(
            columns=self.classifier.feature_names_in_,
            fill_value=0.0,
        )

    def _evaluate(self, x, out, *args, **kwargs):

        composition = self.get_composition(x)

        regression_features = self.prepare_regression_features(
            composition
        )

        classifier_features = self.prepare_classifier_features(
            composition
        )

        tx = self.tx_model.predict(regression_features)[0]
        tg = self.tg_model.predict(regression_features)[0]
        tl = self.tl_model.predict(regression_features)[0]

        gfa_probability = self.classifier.predict_proba(
            classifier_features
        )[0][1]

        # NSGA-II minimizes, so negative values maximize the objectives.
        out["F"] = [
            -float(tx),
            -float(1 / (tg + tl + 1e-9)),
        ]

        # Constraint must be <= 0.
        # GFA probability must be at least 0.5.
        out["G"] = [
            0.5 - float(gfa_probability)
        ]


def run_optimization():

    problem = AlloyOptimizationProblem()

    algorithm = NSGA2(
        pop_size=200,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(prob=0.02, eta=20),
        eliminate_duplicates=True,
    )

    result = minimize(
        problem,
        algorithm,
        termination=("n_gen", 300),
        seed=42,
        verbose=True,
    )

    if result.X is None:
        print("\nNo feasible solutions found.")
        return

    results = []

    for x in result.X:

        composition = problem.get_composition(x)

        features = problem.prepare_regression_features(composition)

        tx = float(problem.tx_model.predict(features)[0])
        tg = float(problem.tg_model.predict(features)[0])
        tl = float(problem.tl_model.predict(features)[0])

        clf_features = problem.prepare_classifier_features(composition)

        probability = float(
            problem.classifier.predict_proba(clf_features)[0][1]
        )

        gamma = float(compute_gamma(tx, tg, tl))

        results.append({
            "composition": composition,
            "Tx": tx,
            "Tg": tg,
            "Tl": tl,
            "gamma": gamma,
            "GFA_probability": probability,
        })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output = pd.DataFrame([
        {
            "Composition": " ".join(
                f"{element}{fraction:.2f}"
                for element, fraction in item["composition"].items()
            ),
            "Tx": item["Tx"],
            "Tg": item["Tg"],
            "Tl": item["Tl"],
            "Gamma": item["gamma"],
            "GFA_probability": item["GFA_probability"],
        }
        for item in results
    ])

    output = output.sort_values(
        by="Gamma",
        ascending=False,
    )

    output.to_csv(
        RESULTS_DIR / "optimized_alloys.csv",
        index=False,
    )

    print("\nOptimization complete!")
    print("\nTop optimized alloys:")
    print(output.head(10).to_string(index=False))

    print(
        f"\nSaved results to: "
        f"{RESULTS_DIR / 'optimized_alloys.csv'}"
    )


if __name__ == "__main__":
    run_optimization()

