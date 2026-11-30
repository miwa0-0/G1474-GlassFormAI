"""Alloy optimization utilities and starter hook for NSGA-II.

Teammate upgrade ideas:
- Install `pymoo` and implement multi-objective NSGA-II over elemental fractions:
  - Objective 1: Maximize Tx (thermal stability)
  - Objective 2: Maximize 1 / (Tl + Tg) (glass-forming parameter gamma = Tx / (Tg + Tl))
- Use the saved `models/best_classifier.joblib` and `models/best_regressor_*.joblib`
  as surrogate fitness functions.
"""

from typing import Union

import numpy as np


def compute_gamma(
    tx: Union[float, np.ndarray],
    tg: Union[float, np.ndarray],
    tl: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    """Compute the glass-forming ability indicator gamma = Tx / (Tg + Tl)."""
    return tx / (tg + tl + 1e-9)
