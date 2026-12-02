from src.optimization import AlloyOptimizationProblem
import numpy as np

problem = AlloyOptimizationProblem(["Al", "Co", "Fe"])
problem.load_models()

composition = [20, 30, 50]

reg_features = problem.prepare_features(composition)
clf_features = problem.prepare_classifier_features(composition)

print("Regression features:", reg_features.shape)
print("Classifier features:", clf_features.shape)

print("\nClassifier feature preview:")
print(clf_features.iloc[:, :5])
x = [20, 30, 50]
out = {}

problem._evaluate(
    np.array(x, dtype=float),
    out,
)

print("\nOptimization objectives:", out["F"])
print("GFA constraint:", out["G"])
