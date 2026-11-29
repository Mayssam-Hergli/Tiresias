"""Unknown-operator flag.

Purpose: say "unknown" instead of forcing a wrong name when the keyer is not
         one of the enrolled operators.
Owner:   Mayssam

Inputs:  class probabilities from the XGBoost model (and/or feature distances).
Outputs: predicted keyer ID or "unknown"; a threshold calibrated at the EER
         point (operator_id/eer.py).
"""
from __future__ import annotations

import numpy as np

UNKNOWN = "unknown"


def calibrate_threshold(proba_known: np.ndarray, proba_unknown: np.ndarray) -> float:
    """Max-probability threshold from held-out known/unknown keyers (EER point)."""
    raise NotImplementedError


def predict_with_unknown(proba: np.ndarray, classes: list[str], threshold: float) -> list[str]:
    raise NotImplementedError
