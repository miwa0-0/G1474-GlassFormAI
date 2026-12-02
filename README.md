<<<<<<< HEAD
# GlassFormAI — Machine Learning Aided Prediction of Glass-Forming Ability of Metallic Glass

Accelerating the discovery of Bulk Metallic Glasses (BMGs) through leak-free machine learning classification, thermal property regression ($T_x$, $T_g$, $T_l$, $D_{\max}$), GFA parameter analysis, and NSGA-II multi-objective alloy composition optimization, paired with an interactive **GlassLab** web interface.

---

## 1. Research Paper Understanding & Methodology

### Problem Statement
Traditional discovery of Bulk Metallic Glasses (BMGs) relies on trial-and-error experimental synthesis and characterization across a vast multi-element compositional space, which is slow and expensive. Glass-Forming Ability (GFA) is governed by complex, non-linear relationships between alloy composition, atomic/electronic structure, and thermal stability parameters.

### Research Objectives
1. **GFA Classification:** Predict whether an alloy composition can form a metallic glass (`gfa` $\in \{0, 1\}$) from composition-derived numerical descriptors.
2. **Thermal Property & $D_{\max}$ Regression:** Predict critical casting diameter ($D_{\max}$) and characteristic temperatures—crystallization onset temperature ($T_x$), glass transition temperature ($T_g$), and liquidus temperature ($T_l$).
3. **Feature Selection & Interpretation:** Reduce high-dimensional atomic descriptors and identify key physical/chemical drivers of GFA.
4. **GFA Parameter Calculation:** Compute composite thermal indicators such as $\gamma = \dfrac{T_x}{T_g + T_l}$, $\Delta T_x = T_x - T_g$, and $T_{rg} = \dfrac{T_g}{T_l}$.
5. **Composition Optimization:** Use trained ML models as surrogates inside an NSGA-II multi-objective optimizer to explore Pareto-optimal candidate compositions in the $\text{Zr–Cu–Ni–Al}$ system.

### Existing Method vs. Proposed ML-Based Method
- **Existing Method:** Experimental arc-melting/casting trials and empirical thermal rules ($\gamma$, $\Delta T_x$, $T_{rg}$) that require synthesizing alloys and measuring $T_g$, $T_x$, and $T_l$ before evaluating GFA.
- **Proposed ML-Based Method:** Converts alloy chemical formulas directly into numerical descriptors (`MagpieData` atomic statistics and elemental composition/entropy features), trains supervised classifiers and regressors using 5-fold cross-validation without data leakage, and couples the trained surrogates with NSGA-II to screen candidate compositions *in silico* prior to experimental validation.

### End-to-End Pipeline
```text
Chemical Formula ──▶ Feature Construction ──▶ Feature Selection ──▶ ML Models (Classification & Regression)
                                                                                  │
Pareto-Optimal Candidate Alloys ◀── NSGA-II Optimization ◀── GFA Indicators (γ, ΔTx, Trg)
```

---

## 2. Project Structure

```text
G1474-GlassFormAI-main/
├── main.py                                  # End-to-end classification & regression pipeline runner
├── app.py                                   # GlassLab Starlette web server & REST API
├── check_model.py                           # Model & optimization sanity-check script
├── requirements.txt                         # Python dependencies
├── README.md                                # Final submission documentation
├── data/
│   ├── raw/
│   │   ├── dataset_01.csv                   # 5,680 alloys, 132 MagpieData descriptors + binary gfa
│   │   └── dataset_02.csv                   # 747 alloys, composition, tx, tg, tl, dmax + derived cols
│   └── processed/
│       ├── clf_train.csv                    # Stratified training split (80%) for classification
│       ├── clf_test.csv                     # Stratified test split (20%) for classification
│       ├── reg_train.csv                    # Training split (80%) for regression
│       └── reg_test.csv                     # Test split (20%) for regression
├── models/
│   ├── best_classifier.joblib               # Best GFA classifier (RandomForest)
│   ├── best_regressor_dmax.joblib           # Best Dmax regressor (ExtraTrees)
│   ├── best_regressor_tx.joblib             # Best Tx regressor (XGBoost)
│   ├── best_regressor_tg.joblib             # Best Tg regressor (ExtraTrees)
│   └── best_regressor_tl.joblib             # Best Tl regressor (ExtraTrees)
├── results/
│   ├── baseline_summary.json                # Full JSON summary of classification & regression runs
│   ├── classification_metrics.csv           # 5-fold CV & test metrics for all classifiers
│   ├── classification_feature_importances.csv # Ranked features from RandomForest importance
│   ├── regression_dmax_metrics.csv          # 5-fold CV & test metrics for Dmax
│   ├── regression_tx_metrics.csv            # 5-fold CV & test metrics for Tx
│   ├── regression_tg_metrics.csv            # 5-fold CV & test metrics for Tg
│   ├── regression_tl_metrics.csv            # 5-fold CV & test metrics for Tl
│   ├── optimized_alloys.csv                 # NSGA-II Pareto-optimal Zr-Cu-Ni-Al candidates
│   ├── roc_curves.png                       # ROC curves on held-out test set
│   ├── confusion_matrix.png                 # Confusion matrix for best classifier
│   ├── top_features.png                     # Top 15 most important classification features
│   └── regression_pred_vs_actual.png        # Predicted vs. actual scatter plot
├── src/
│   ├── config.py                            # Paths, random seeds (42), CV folds (5), thresholds
│   ├── data_cleaning.py                     # Cleaning, inf/NaN handling, leak-free train/test splits
│   ├── feature_engineering.py               # Formula parser, mixing entropy, Magpie ratio features
│   ├── feature_selection.py                 # Variance, correlation, and RF importance selection
│   ├── classification.py                    # GFA binary classifiers (RF, LightGBM, XGBoost, LR)
│   ├── regression.py                        # Multi-target regressors (ExtraTrees, RF, XGBoost, Ridge)
│   ├── evaluation.py                        # ROC, confusion matrix, feature importance & scatter plots
│   ├── prediction.py                        # GlassFormPredictor inference wrapper (pymatgen/matminer)
│   └── optimization.py                      # compute_gamma() & NSGA-II AlloyOptimizationProblem
└── web/
    ├── index.html                           # GlassLab interactive dashboard UI
    ├── app.js                               # Frontend API integration
    └── styles.css                           # Dashboard styling
```

---

## 3. Quickstart

### Installation
```bash
pip install -r requirements.txt
```

### 1. Train & Evaluate All Models
Runs GFA classification (`dataset_01.csv`) and regression for `dmax`, `tx`, `tg`, and `tl` (`dataset_02.csv`) with 5-fold cross-validation (`RANDOM_STATE=42`), saving models to `models/` and metrics/plots to `results/`:
```bash
python main.py
```

### 2. Run NSGA-II Composition Optimization
Explores Pareto-optimal $\text{Zr–Cu–Ni–Al}$ alloys using the trained classifier and thermal regressors, exporting candidates to `results/optimized_alloys.csv`:
```bash
python -m src.optimization
```

### 3. Launch the GlassLab Web Application
Starts the Starlette/Uvicorn server (default port `8000`) for live alloy prediction (at.% or wt.%), model evaluation, feature importance, and interactive NSGA-II optimization:
```bash
python app.py
```
Then open `http://127.0.0.1:8000` in your browser.

---

## 4. Data Cleaning, Feature Engineering & Selection

### Dataset & Cleaning (`src/data_cleaning.py`)
- **Classification (`dataset_01.csv`):** 5,680 alloy records (4,035 positive `gfa=1`, 1,645 negative `gfa=0`). Cleaning replaces `±inf` with `NaN`, drops duplicate `Composition` rows and missing `gfa` targets, removes non-feature columns (`Unnamed: 0`, `Composition`, `gfa`), imputes remaining numeric `NaN` values with the column median, and creates an 80/20 stratified split.
- **Regression (`dataset_02.csv`):** 747 alloy records. Only `['composition', 'tx', 'tg', 'tl', 'dmax']` are loaded—explicitly excluding the 2,625 polynomial columns derived from `tx, tg, tl` to prevent target leakage.

### Feature Engineering (`src/feature_engineering.py` & `src/prediction.py`)
- **Classification:** Uses 132 `MagpieData` elemental statistical descriptors (e.g., `mean`, `avg_dev`, `range`, `minimum`, `maximum`, `mode` of atomic properties such as electronegativity, covalent radius, valence, melting temperature, Mendeleev number, and `GSvolume_pa`) plus 2 engineered spread ratios (`eng_en_spread_ratio`, `eng_radius_spread_ratio`) for 134 total features. For live inference and NSGA-II evaluation, descriptors are computed on the fly from chemical formulas using `pymatgen` and `matminer`'s `ElementProperty.from_preset("magpie")`.
- **Regression:** Parses chemical formulas into normalized elemental fractions (`elem_*`) plus compositional summary descriptors (`comp_num_elements`, `comp_max_fraction`, `comp_mixing_entropy`), yielding 46 leak-free features.

### Feature Selection (`src/feature_selection.py`)
Fit strictly on `X_train` to prevent data leakage:
1. **Variance Filtering:** Removes near-constant features (`VARIANCE_THRESHOLD = 1e-5`).
2. **Correlation Filtering:** Prunes upper-triangle collinear features (`CORRELATION_THRESHOLD = 0.95`).
3. **Embedded Ranking:** Ranks remaining features using a 200-tree `RandomForestClassifier` and selects the top 40 features (`TOP_K_FEATURES = 40`).

**Top 5 Most Important Classification Features (`results/classification_feature_importances.csv`):**
1. `MagpieData avg_dev Electronegativity` (`0.0388`)
2. `MagpieData avg_dev CovalentRadius` (`0.0367`)
3. `MagpieData avg_dev Number` (`0.0293`)
4. `MagpieData avg_dev SpaceGroupNumber` (`0.0283`)
5. `MagpieData mean Number` (`0.0281`)

---

## 5. Experimental Results

All results below were generated by running `python main.py` (`RANDOM_STATE=42`, 5-fold CV, 80/20 train/test split).

### 5.1 GFA Binary Classification (`dataset_01.csv` — 40 Selected Features)
=======
# GlassFormAI — Machine Learning Aided Prediction of Metallic Glass Forming Ability

Accelerating the discovery of high-performance amorphous alloys (metallic glasses) through data-driven modeling, thermal property prediction, and multi-objective alloy optimization.

---

## Project Overview

Traditional discovery of Bulk Metallic Glasses (BMGs) relies on slow, expensive trial-and-error synthesis across a vast compositional search space. Glass-Forming Ability (GFA) depends on complex, non-linear relationships between alloy composition, atomic/electronic structure, and thermal parameters:

- $T_g$: Glass transition temperature
- $T_x$: Crystallization onset temperature
- $T_l$: Liquidus temperature
- $D_{\max}$: Critical casting diameter (mm)
- $\gamma = \dfrac{T_x}{T_g + T_l}$: Composite thermal stability indicator

**GlassFormAI** provides a clean, leak-free, reproducible machine learning pipeline to:
1. **Classify** whether an alloy composition can form a metallic glass (`gfa` $\in \{0, 1\}$) using 132 MagpieData atomic descriptors (`dataset_01.csv`).
2. **Predict** critical diameter $D_{\max}$ (and thermal properties $T_x, T_g, T_l$) from alloy composition (`dataset_02.csv`).
3. **Optimize** novel Pareto-optimal alloy compositions (e.g., via NSGA-II) using trained ML models as surrogate evaluators.

### Tech Stack
- **Language**: Python 3.12+
- **ML & Data**: `numpy`, `pandas`, `scikit-learn`, `xgboost`, `lightgbm`, `scipy`, `joblib`
- **Visualization**: `matplotlib`, `seaborn`

### Folder Structure

```text
G1474-GlassFormAI-main/
├── main.py                         # End-to-end baseline pipeline runner
├── requirements.txt                # Python package dependencies
├── README.md                       # Project documentation & team roadmap
├── .gitignore                      # Git ignore rules
├── data/
│   ├── raw/
│   │   ├── dataset_01.csv          # 5,680 alloys, 132 MagpieData descriptors + binary gfa
│   │   └── dataset_02.csv          # 747 alloys, composition, tx, tg, tl, dmax + 2,625 derived features
│   └── processed/
│       ├── clf_train.csv           # Stratified training split (80%) for classification
│       ├── clf_test.csv            # Stratified test split (20%) for classification
│       ├── reg_train.csv           # Training split (80%) for Dmax regression
│       └── reg_test.csv            # Test split (20%) for Dmax regression
├── models/
│   ├── best_classifier.joblib      # Best baseline GFA classifier (RandomForest)
│   └── best_regressor_dmax.joblib  # Best baseline Dmax regressor (ExtraTrees)
├── results/
│   ├── baseline_summary.json                   # Full JSON summary of baseline run
│   ├── classification_metrics.csv              # 5-fold CV & test metrics for all classifiers
│   ├── classification_feature_importances.csv  # Ranked features from RF importance
│   ├── regression_dmax_metrics.csv             # 5-fold CV & test metrics for all regressors
│   ├── roc_curves.png                          # ROC curves on held-out test set
│   ├── confusion_matrix.png                    # Confusion matrix for best classifier
│   ├── top_features.png                        # Top 15 most important features
│   └── regression_pred_vs_actual.png           # Predicted vs. actual Dmax scatter plot
└── src/
    ├── __init__.py
    ├── config.py                   # Central paths, random seeds, CV folds, thresholds
    ├── data_cleaning.py            # Data loading, cleaning, and train/test splitting
    ├── feature_engineering.py      # Formula parser & domain feature hooks
    ├── feature_selection.py        # Variance/correlation filtering & RF ranking
    ├── classification.py           # Baseline GFA binary classifiers
    ├── regression.py               # Baseline Dmax regressors
    ├── evaluation.py               # Diagnostic plots & metric visualizations
    └── optimization.py             # Gamma indicator helper & NSGA-II hook
```

### Quickstart

```bash
pip install -r requirements.txt
python main.py
```

---

## What We've Done So Far (Baseline Implementation)

We built a complete, leak-free, reproducible baseline pipeline divided into modular files:

- **`main.py`**: Orchestrates both the GFA classification pipeline (`run_classification_pipeline`) and the $D_{\max}$ regression pipeline (`run_regression_pipeline`), saves diagnostic plots, and writes `results/baseline_summary.json`.
- **`src/config.py`**: Centralizes project paths (`PROJECT_ROOT`, `DATA_RAW_DIR`, `DATA_PROCESSED_DIR`, `MODELS_DIR`, `RESULTS_DIR`), reproducibility settings (`RANDOM_STATE=42`, `TEST_SIZE=0.2`, `N_CV_FOLDS=5`), target/drop column names, and baseline feature-selection thresholds (`VARIANCE_THRESHOLD=1e-5`, `CORRELATION_THRESHOLD=0.95`, `TOP_K_FEATURES=40`).
- **`src/data_cleaning.py`**:
  - `load_and_clean_classification_data()`: Loads `dataset_01.csv` (5,680 alloys; 4,035 positive `gfa=1`, 1,645 negative `gfa=0`), replaces `±inf` with `NaN`, removes duplicate compositions, drops `Unnamed: 0` / `Composition` / `gfa` from `X`, and imputes any missing numeric values with the column median.
  - `load_and_clean_regression_data()`: Loads `dataset_02.csv` (747 alloys) keeping only `['composition', 'tx', 'tg', 'tl', 'dmax']`—explicitly excluding the 2,625 polynomial columns derived from `tx, tg, tl` to avoid target leakage.
  - `make_classification_split()` & `make_regression_split()`: Creates 80/20 splits (stratified on `gfa` for classification) and saves them to `data/processed/`.
- **`src/feature_engineering.py`**:
  - `parse_composition()` & `build_composition_features()`: Parses chemical formula strings (e.g., `Cu2 Nb32.75 Ni60.25 Zr5`) into normalized elemental fractions (`elem_*`) plus compositional summary features (`comp_num_elements`, `comp_max_fraction`, `comp_mixing_entropy`).
  - `engineer_classification_features()`: Adds safe domain spread ratios (`eng_en_spread_ratio`, `eng_radius_spread_ratio`) on top of the 132 `MagpieData` descriptors (yielding 134 features).
  - `engineer_regression_features()`: Builds 46 leak-free composition features for `dmax` prediction.
- **`src/feature_selection.py`**:
  - `remove_low_variance_and_correlated()`: Fits `VarianceThreshold` and upper-triangle correlation pruning strictly on `X_train` (preventing test-set leakage).
  - `select_top_features()`: Ranks remaining features using a 200-tree `RandomForest`, selects the top 40 features, and exports `results/classification_feature_importances.csv`.
- **`src/classification.py`**:
  - Trains and evaluates 4 baseline models (`RandomForest`, `LightGBM`, `XGBoost` with `binary:logistic`, and `LogisticRegression` with `StandardScaler` inside a `Pipeline`) using 5-fold `StratifiedKFold` CV and a held-out test set. Saves the best model by CV ROC-AUC to `models/best_classifier.joblib` and metrics to `results/classification_metrics.csv`.
- **`src/regression.py`**:
  - Trains and evaluates 4 baseline regressors (`ExtraTrees`, `RandomForest`, `XGBoost`, and `Ridge` with `StandardScaler`) for `dmax` using 5-fold `KFold` CV and a held-out test set. Saves the best model by CV $R^2$ to `models/best_regressor_dmax.joblib` and metrics to `results/regression_dmax_metrics.csv`.
- **`src/evaluation.py`**:
  - Generates `roc_curves.png`, `confusion_matrix.png`, `top_features.png`, and `regression_pred_vs_actual.png` in `results/`.
- **`src/optimization.py`**:
  - Implements `compute_gamma(tx, tg, tl)` and provides a documented starter hook for NSGA-II multi-objective alloy optimization.

---

## Baseline Results

All results below were generated by running `python main.py` with `RANDOM_STATE=42` and 5-fold cross-validation.

### 1. GFA Binary Classification (`dataset_01.csv` — 5,680 alloys, 40 selected features)
>>>>>>> e75973569e44ac53c42c8bd2350134507535229d

| Model | CV ROC-AUC (Mean ± Std) | CV Accuracy | CV F1 | Test ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RandomForest** *(Best CV)* | **0.9373 ± 0.0086** | **0.8790** | **0.9169** | 0.9494 | 0.8917 | 0.9024 | 0.9504 | 0.9258 |
| **LightGBM** | 0.9314 ± 0.0106 | 0.8770 | 0.9153 | **0.9503** | **0.8970** | **0.9049** | **0.9554** | **0.9295** |
| **XGBoost** | 0.9270 ± 0.0100 | 0.8697 | 0.9105 | 0.9439 | 0.8873 | 0.9027 | 0.9430 | 0.9224 |
| **LogisticRegression** | 0.8108 ± 0.0040 | 0.7918 | 0.8628 | 0.8316 | 0.8011 | 0.8147 | 0.9318 | 0.8694 |

<<<<<<< HEAD
### 5.2 Regression Results (`dataset_02.csv` — 46 Composition Features)

#### $D_{\max}$ Prediction (`results/regression_dmax_metrics.csv`)
=======
### 2. $D_{\max}$ Regression (`dataset_02.csv` — 747 alloys, 46 composition features)

>>>>>>> e75973569e44ac53c42c8bd2350134507535229d
| Model | CV $R^2$ (Mean ± Std) | CV RMSE | CV MAE | Test $R^2$ | Test RMSE | Test MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ExtraTrees** *(Best CV)* | **0.6723 ± 0.0788** | **2.7434** | **1.7005** | 0.6798 | 2.5350 | **1.6323** |
| **RandomForest** | 0.6076 ± 0.0578 | 2.9916 | 1.9107 | 0.6353 | 2.7053 | 1.8032 |
| **XGBoost** | 0.5672 ± 0.0709 | 3.1415 | 2.0175 | **0.6916** | **2.4881** | 1.7499 |
| **Ridge** | -3.0845 ± 6.1880 | 7.4544 | 3.3692 | 0.3774 | 3.5348 | 2.7114 |

<<<<<<< HEAD
#### $T_x$ Prediction (`results/regression_tx_metrics.csv`)
| Model | CV $R^2$ (Mean ± Std) | CV RMSE | CV MAE | Test $R^2$ | Test RMSE | Test MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** *(Best CV)* | **0.9704 ± 0.0173** | **28.1135** | 15.7632 | 0.9020 | 57.6782 | 21.9954 |
| **ExtraTrees** | 0.9653 ± 0.0211 | 30.4767 | **13.5217** | **0.9748** | **29.2700** | **14.5896** |
| **RandomForest** | 0.9630 ± 0.0164 | 32.2384 | 16.4588 | 0.9038 | 57.1575 | 21.5390 |
| **Ridge** | 0.8628 ± 0.1210 | 58.4776 | 30.6013 | 0.9470 | 42.4213 | 26.6146 |

#### $T_g$ Prediction (`results/regression_tg_metrics.csv`)
| Model | CV $R^2$ (Mean ± Std) | CV RMSE | CV MAE | Test $R^2$ | Test RMSE | Test MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ExtraTrees** *(Best CV)* | **0.9128 ± 0.0449** | **76.9838** | **32.6154** | **0.9661** | **51.1840** | **28.9170** |
| **Ridge** | 0.9004 ± 0.0501 | 82.8049 | 44.8565 | 0.9572 | 57.4807 | 41.5164 |
| **RandomForest** | 0.8962 ± 0.0439 | 85.2582 | 39.3336 | 0.8842 | 94.5781 | 40.5490 |
| **XGBoost** | 0.8858 ± 0.0459 | 89.2088 | 39.8521 | 0.8853 | 94.1447 | 41.0069 |

#### $T_l$ Prediction (`results/regression_tl_metrics.csv`)
| Model | CV $R^2$ (Mean ± Std) | CV RMSE | CV MAE | Test $R^2$ | Test RMSE | Test MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ExtraTrees** *(Best CV)* | **0.9564 ± 0.0290** | **35.3687** | **15.9763** | **0.9758** | **28.9323** | **15.5000** |
| **RandomForest** | 0.9481 ± 0.0275 | 39.2852 | 20.5072 | 0.9404 | 45.4227 | 20.5338 |
| **XGBoost** | 0.9382 ± 0.0472 | 41.2283 | 21.5358 | 0.9374 | 46.5643 | 22.0043 |
| **Ridge** | 0.8050 ± 0.2301 | 69.0847 | 34.5089 | 0.9426 | 44.5682 | 26.9168 |

---

## 6. GFA Parameters & NSGA-II Optimization

### GFA Indicator Calculation
`compute_gamma(tx, tg, tl)` in `src/optimization.py` computes the composite thermal stability parameter $\gamma = \dfrac{T_x}{T_g + T_l}$. The web API (`app.py`) also reports supercooled liquid region $\Delta T_x = T_x - T_g$ and reduced glass transition temperature $T_{rg} = \dfrac{T_g}{T_l}$.

### NSGA-II Multi-Objective Optimization (`src/optimization.py`)
- **Alloy System & Bounds:** $\text{Zr–Cu–Ni–Al}$ with $\text{Cu} \in [5, 20]$, $\text{Ni} \in [5, 20]$, $\text{Al} \in [5, 10]$, and $\text{Zr} = 100 - \text{Cu} - \text{Ni} - \text{Al}$.
- **Objectives (Maximized):** $T_x$ and $\dfrac{1}{T_g + T_l}$.
- **Constraint:** Predicted GFA probability $\ge 0.50$ from the trained classifier.
- **NSGA-II Hyperparameters:** Population size = `200`, Generations = `300`, SBX Crossover probability = `0.9` ($\eta = 15$), Polynomial Mutation probability = `0.02` ($\eta = 20$), seed = `42`.
- **Sample Pareto-Optimal Candidates (`results/optimized_alloys.csv`):**
  - `Zr79.05 Cu5.85 Ni5.18 Al9.92` — $T_x = 694.12$, $T_g = 1213.60$, $T_l = 712.06$, $\gamma = 0.3605$, GFA prob $= 0.955$
  - `Zr52.65 Cu19.99 Ni19.97 Al7.40` — $T_x = 680.78$, $T_g = 1139.48$, $T_l = 751.39$, $\gamma = 0.3600$, GFA prob $= 1.000$

> **Note on Experimental Validation:** ML-predicted thermal properties, $\gamma$ values, and NSGA-II candidate compositions are computational predictions—not experimentally confirmed metallic glasses. Candidate alloys must be synthesized and verified experimentally (e.g., via arc melting, X-ray diffraction, and DSC).

---

## 7. Limitations & Future Scope

### Limitations
- **Statistical Correlation vs. Causation:** Feature importance rankings identify statistical associations in the training data and do not by themselves prove physical causation.
- **Surrogate & Dataset Scope:** Regression models currently use 46 elemental-fraction and mixing-entropy features rather than full 132 `MagpieData` descriptors, and `load_and_clean_regression_data()` drops rows with any missing target rather than maintaining separate valid sets per property.
- **Unphysical Surrogate Extrapolation:** In regions sparse in training data, surrogate predictions (e.g., $T_g > T_l$ in some unconstrained NSGA-II candidates) can violate physical ordering constraints unless explicitly constrained.
- **Guide Scope Differences:** The baseline uses `RandomForest`, `LightGBM`, `XGBoost`, `LogisticRegression`, `ExtraTrees`, and `Ridge` rather than `SVC`, `GaussianNB`, `DecisionTreeRegressor`, `MLPRegressor`, and `LinearRegression`, and does not yet include RFE, Exhaustive Feature Selection, PDP/ICE plots, or a Pareto-front visualization.

### Future Scope
- Enrich regression features with full `MagpieData` and metallurgical descriptors ($\delta$, $\text{VEC}$, $\Delta\chi$, $\Delta H_{\text{mix}}$).
- Add `SVC`, `ExtraTreesClassifier`, `GaussianNB`, `DecisionTreeRegressor`, `MLPRegressor`, and `LinearRegression` for direct paper benchmarking, plus RFE/Exhaustive feature selection.
- Add Partial Dependence Plots (PDP), Individual Conditional Expectation (ICE) plots, per-target regression scatter plots, and a Pareto-front plot.
- Enforce thermodynamic feasibility constraints (e.g., $T_g < T_x < T_l$) inside the NSGA-II problem formulation.
=======
---

## Team Upgrade Roadmap (What Teammates Are Supposed to Do)

Each of the 4 teammates can own one upgrade track in a dedicated branch and merge improvements back into `main`:

### Teammate 1 — Feature Engineering & Feature Selection
**Target files**: `src/feature_engineering.py`, `src/feature_selection.py`, `src/config.py`
- **Metallurgical domain features**: Add physical descriptors such as atomic size mismatch ($\delta$), valence electron concentration (VEC), electronegativity difference ($\Delta\chi$), and mixing enthalpy ($\Delta H_{\text{mix}}$).
- **Upgrade `dataset_02.csv` features**: Replace/augment the 46 raw element-fraction features in `engineer_regression_features()` with full MagpieData-style atomic descriptors (using `matminer` or an elemental property lookup table) so the regressor has rich physical signals instead of just element percentages.
- **Better feature selection**: Test `RFECV` (Recursive Feature Elimination with CV) or SHAP-based ranking instead of a fixed `TOP_K_FEATURES = 40`, and log how CV ROC-AUC / $R^2$ changes across feature counts.

### Teammate 2 — Hyperparameter Tuning & Class Imbalance Handling
**Target files**: `src/classification.py`, `src/regression.py`, `src/config.py`
- **Hyperparameter optimization**: Use `Optuna` or `RandomizedSearchCV` (strictly inside training CV folds—never on `X_test`) to tune `RandomForest`, `LightGBM`, `XGBoost`, and `ExtraTrees` (e.g., `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `num_leaves`).
- **Imbalance & threshold tuning**: `dataset_01.csv` has a ~2.45:1 positive-to-negative ratio (`4035` vs `1645`). Experiment with `class_weight="balanced"`, `scale_pos_weight`, and decision-threshold tuning to improve precision/recall balance on non-glass formers (`gfa=0`).
- **Target transformation for regression**: Test `log1p(dmax)` transformation during training (with `TransformedTargetRegressor`) to see if it reduces RMSE on skewed `dmax` values.

### Teammate 3 — Model Ensembling & Physical Explainability
**Target files**: `src/classification.py`, `src/regression.py`, `src/evaluation.py`
- **Ensembling**: Build a `VotingClassifier` (soft voting) and `StackingClassifier` combining the tuned `RandomForest`, `LightGBM`, `XGBoost`, and optionally `CatBoost` models. Do the same with `StackingRegressor` for `dmax`.
- **Probability calibration**: Apply `CalibratedClassifierCV` so predicted GFA probabilities are well-calibrated for downstream alloy screening.
- **Model physics & explainability**: Add Partial Dependence Plots (PDP), Individual Conditional Expectation (ICE) plots, and SHAP summary plots in `src/evaluation.py` to explain how `GSvolume_pa`, `Electronegativity`, and `NdUnfilled` drive GFA and thermal stability.

### Teammate 4 — Thermal Property Modeling ($T_x, T_g, T_l$) & NSGA-II Optimization
**Target files**: `src/regression.py`, `src/optimization.py`, `main.py`
- **Thermal property regressors**: Extend `run_regression_pipeline()` to train and save `ExtraTrees` / `XGBoost` regressors for `tx`, `tg`, and `tl` (in addition to `dmax`) using leak-free composition features.
- **Multi-objective NSGA-II optimization**: Install `pymoo` and implement NSGA-II in `src/optimization.py` over target alloy systems (e.g., `Zr-Cu-Ni-Al`) using the trained classifier and thermal regressors as surrogate models:
  - **Objective 1**: Maximize $T_x$ (thermal stability of the amorphous state)
  - **Objective 2**: Maximize $\frac{1}{T_l + T_g}$ (maximizing $\gamma = \frac{T_x}{T_g + T_l}$)
  - **Constraint**: Predicted GFA probability $\ge 0.90$ and elemental fractions summing to `1.0`
- **Output**: Export the Pareto-optimal alloy compositions and a Pareto-front visualization to `results/`.
>>>>>>> e75973569e44ac53c42c8bd2350134507535229d
