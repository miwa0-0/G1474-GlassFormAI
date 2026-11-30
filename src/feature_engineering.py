"""Feature engineering for metallic glass composition and thermal properties.

Teammate upgrade ideas:
- Add metallurgical domain descriptors (atomic size difference delta, mixing entropy,
  valence electron concentration VEC, electronegativity difference).
- Add interaction ratios between MagpieData mean and range/avg_dev features.
"""

import re
from typing import Dict, Tuple

import numpy as np
import pandas as pd

_ELEMENT_PATTERN = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]+)?")


def parse_composition(formula: str) -> Dict[str, float]:
    """Parse a chemical formula string into normalized atomic fractions."""
    counts: Dict[str, float] = {}
    for elem, amt in _ELEMENT_PATTERN.findall(str(formula)):
        val = float(amt) if amt else 1.0
        counts[elem] = counts.get(elem, 0.0) + val

    total = sum(counts.values())
    if total <= 0:
        return {}
    return {elem: val / total for elem, val in counts.items()}


def build_composition_features(formulas: pd.Series) -> pd.DataFrame:
    """Convert a Series of alloy formulas into elemental fraction & entropy features."""
    parsed = [parse_composition(f) for f in formulas]
    frac_df = pd.DataFrame(parsed).fillna(0.0)
    frac_df.columns = [f"elem_{col}" for col in frac_df.columns]

    # Summary compositional features
    probs = frac_df.to_numpy(dtype=float)
    num_elements = (probs > 0).sum(axis=1)
    max_fraction = probs.max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(probs > 0, np.log(probs), 0.0)
    mixing_entropy = -(probs * log_p).sum(axis=1)

    summary_df = pd.DataFrame(
        {
            "comp_num_elements": num_elements,
            "comp_max_fraction": max_fraction,
            "comp_mixing_entropy": mixing_entropy,
        },
        index=formulas.index,
    )
    frac_df.index = formulas.index
    return pd.concat([summary_df, frac_df], axis=1)


def engineer_classification_features(X: pd.DataFrame) -> pd.DataFrame:
    """Apply baseline feature engineering for dataset_01 (MagpieData descriptors).

    Currently adds lightweight ratio/spread features on top of MagpieData.
    Extend this function to test new domain features.
    """
    X_eng = X.copy()

    # Example domain ratios (safe division)
    if {
        "MagpieData mean Electronegativity",
        "MagpieData range Electronegativity",
    }.issubset(X_eng.columns):
        X_eng["eng_en_spread_ratio"] = X_eng["MagpieData range Electronegativity"] / (
            X_eng["MagpieData mean Electronegativity"] + 1e-6
        )

    if {
        "MagpieData mean CovalentRadius",
        "MagpieData range CovalentRadius",
    }.issubset(X_eng.columns):
        X_eng["eng_radius_spread_ratio"] = X_eng["MagpieData range CovalentRadius"] / (
            X_eng["MagpieData mean CovalentRadius"] + 1e-6
        )

    return X_eng


def engineer_regression_features(
    df: pd.DataFrame,
    composition_col: str = "composition",
) -> Tuple[pd.DataFrame, pd.Series]:
    """Build leak-free composition features for predicting dmax (or thermal targets)."""
    X_comp = build_composition_features(df[composition_col])
    y_dmax = df["dmax"].copy()
    return X_comp, y_dmax
