"""Unknown-operator flag.

Purpose: say "unknown" instead of forcing a wrong name when the keyer is not
         one of the enrolled operators.
Owner:   Mayssam (built by Youssef)

Inputs:  per-window scores: the known-score of operator_id/train.py (distance
         to the predicted keyer's enrolment), or any probability-like score.
Outputs: predicted keyer ID or "unknown"; a threshold on that score calibrated
         at the EER point (operator_id/eer.py).
"""
from __future__ import annotations

import numpy as np

from operator_id.eer import equal_error_rate

UNKNOWN = "unknown"


def calibrate_threshold(proba_known: np.ndarray, proba_unknown: np.ndarray) -> float:
    """Max-probability threshold from held-out known/unknown keyers (EER point).

    Inputs are the score of each test window (higher = more like an enrolled keyer).
    """
    return equal_error_rate(proba_known, proba_unknown)[1]


def predict_with_unknown(proba: np.ndarray, classes: list[str], threshold: float) -> list[str]:
    """Top class per row of proba (n, n_classes), or UNKNOWN when its probability < threshold."""
    proba = np.atleast_2d(proba)
    best = proba.argmax(axis=1)
    return [classes[k] if proba[i, k] >= threshold else UNKNOWN for i, k in enumerate(best)]
