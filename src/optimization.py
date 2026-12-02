
"""Zr-Cu-Ni-Al alloy optimization using NSGA-II."""

import json
import joblib
import numpy as np
import pandas as pd

from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty

<<<<<<< HEAD
from pymoo.core.problem import Problem
=======
from pymoo.core.problem import ElementwiseProblem
>>>>>>> e75973569e44ac53c42c8bd2350134507535229d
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


<<<<<<< HEAD
class AlloyOptimizationProblem(Problem):

    def __init__(self, xl=None, xu=None, min_gfa: float = 0.5):
=======
class AlloyOptimizationProblem(ElementwiseProblem):

    def __init__(self):
>>>>>>> e75973569e44ac53c42c8bd2350134507535229d
        # Decision variables: Cu, Ni, Al (Zr is the balance).
        super().__init__(
            n_var=3,
            n_obj=2,
            n_ieq_constr=1,
<<<<<<< HEAD
            xl=np.array([5.0, 5.0, 5.0] if xl is None else xl, dtype=float),
            xu=np.array([20.0, 20.0, 10.0] if xu is None else xu, dtype=float),
        )

        self.elements = ["Zr", "Cu", "Ni", "Al"]
        self.min_gfa = float(min_gfa)
=======
            xl=np.array([5.0, 5.0, 5.0]),
            xu=np.array([20.0, 20.0, 10.0]),
        )

        self.elements = ["Zr", "Cu", "Ni", "Al"]
>>>>>>> e75973569e44ac53c42c8bd2350134507535229d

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

<<<<<<< HEAD
        # Avoid per-call joblib worker pool overhead during batched NSGA-II evaluation.
        for model in (self.tx_model, self.tg_model, self.tl_model, self.classifier):
            if hasattr(model, "n_jobs"):
                model.n_jobs = 1

        self.regression_features = self.tx_model.feature_names_in_

        self.featurizer = ElementProperty.from_preset("magpie")
        ds = self.featurizer.data_source
        self._magpie_labels = self.featurizer.feature_labels()
        self._magpie_matrix = np.array(
            [
                [
                    ds.get_elemental_property(Composition(el).elements[0], prop)
                    for prop in self.featurizer.features
                ]
                for el in self.elements
            ],
            dtype=float,
        )
=======
        self.regression_features = self.tx_model.feature_names_in_

        self.featurizer = ElementProperty.from_preset("magpie")
>>>>>>> e75973569e44ac53c42c8bd2350134507535229d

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

<<<<<<< HEAD
    def _normalized_weights(self, X: np.ndarray) -> np.ndarray:
        """Convert (N, 3) [Cu, Ni, Al] array into (N, 4) normalized [Zr, Cu, Ni, Al] fractions."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        zr = 100.0 - X_arr[:, 0] - X_arr[:, 1] - X_arr[:, 2]
        amounts = np.column_stack([zr, X_arr[:, 0], X_arr[:, 1], X_arr[:, 2]])
        amounts = np.clip(amounts, 0.0, None)
        totals = np.maximum(amounts.sum(axis=1, keepdims=True), 1e-12)
        return amounts / totals

    def prepare_regression_features_batch(self, X: np.ndarray) -> pd.DataFrame:
        """Vectorized regression feature preparation for a batch of (N, 3) decision vectors."""
        weights = self._normalized_weights(X)
        num_elements = (weights > 0).sum(axis=1)
        max_fraction = weights.max(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_w = np.where(weights > 0, np.log(weights), 0.0)
        mixing_entropy = -(weights * log_w).sum(axis=1)

        data = {
            "comp_num_elements": num_elements,
            "comp_max_fraction": max_fraction,
            "comp_mixing_entropy": mixing_entropy,
        }
        for idx, el in enumerate(self.elements):
            data[f"elem_{el}"] = weights[:, idx]

        features = pd.DataFrame(data)
        return features.reindex(columns=self.regression_features, fill_value=0.0)

    def prepare_classifier_features_batch(self, X: np.ndarray) -> pd.DataFrame:
        """Vectorized Magpie + engineered feature preparation for a batch of (N, 3) vectors."""
        weights = self._normalized_weights(X)
        mask = weights[:, :, None] > 0
        P = self._magpie_matrix[None, :, :]

        mins = np.where(mask, P, np.inf).min(axis=1)
        maxs = np.where(mask, P, -np.inf).max(axis=1)
        rngs = maxs - mins
        means = weights @ self._magpie_matrix
        avg_devs = np.einsum("ne,nep->np", weights, np.abs(P - means[:, None, :]))
        modes = self._magpie_matrix[np.argmax(weights, axis=1)]

        stat_map = {
            "minimum": mins,
            "maximum": maxs,
            "range": rngs,
            "mean": means,
            "avg_dev": avg_devs,
            "mode": modes,
        }
        magpie_arr = np.stack([stat_map[s] for s in self.featurizer.stats], axis=-1).reshape(
            len(weights), -1
        )
        features = pd.DataFrame(magpie_arr, columns=self._magpie_labels)
        features = engineer_classification_features(features)
        return features.reindex(columns=self.classifier.feature_names_in_, fill_value=0.0)

    def _evaluate(self, X, out, *args, **kwargs):
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))

        regression_features = self.prepare_regression_features_batch(X_arr)
        classifier_features = self.prepare_classifier_features_batch(X_arr)

        tx = self.tx_model.predict(regression_features).astype(float)
        tg = self.tg_model.predict(regression_features).astype(float)
        tl = self.tl_model.predict(regression_features).astype(float)
        gfa_probability = self.classifier.predict_proba(classifier_features)[:, 1].astype(float)

        # NSGA-II minimizes, so negative values maximize the objectives.
        out["F"] = np.column_stack([-tx, -(1.0 / (tg + tl + 1e-9))])

        # Constraint must be <= 0 (GFA probability >= min_gfa).
        out["G"] = (self.min_gfa - gfa_probability)[:, None]
=======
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
>>>>>>> e75973569e44ac53c42c8bd2350134507535229d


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

