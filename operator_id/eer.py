"""Equal error rate for the unknown-operator flag.

Purpose: measure how well "known keyer" and "unknown keyer" windows are
         separated by the classifier's confidence, and give the threshold
         where false accepts = false rejects.
Owner:   Mayssam

Inputs:  confidence scores for windows from enrolled keyers (genuine) and from
         the held-out "unknown" keyer (impostor); see eval/splits.py.
Outputs: EER (float in [0, 1]), threshold at the EER, DET/ROC curve points.
"""
from __future__ import annotations

import numpy as np


def det_curve(scores_known: np.ndarray, scores_unknown: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (false_accept_rate, false_reject_rate, thresholds)."""
    raise NotImplementedError


def equal_error_rate(scores_known: np.ndarray, scores_unknown: np.ndarray) -> tuple[float, float]:
    """-> (eer, threshold)."""
    raise NotImplementedError
