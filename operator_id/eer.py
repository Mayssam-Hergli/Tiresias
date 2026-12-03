"""Equal error rate for the unknown-operator flag.

Purpose: measure how well "known keyer" and "unknown keyer" windows are
         separated by the classifier's confidence, and give the threshold
         where false accepts = false rejects.
Owner:   Mayssam (built by Youssef)

Inputs:  confidence scores for windows from enrolled keyers (genuine) and from
         the held-out "unknown" keyer (impostor); see eval/splits.py.
Outputs: EER (float in [0, 1]), threshold at the EER, DET/ROC curve points.
"""
from __future__ import annotations

import numpy as np


def det_curve(scores_known: np.ndarray, scores_unknown: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (false_accept_rate, false_reject_rate, thresholds); accept when score >= threshold."""
    known, unknown = np.asarray(scores_known, float), np.asarray(scores_unknown, float)
    thresholds = np.unique(np.concatenate([known, unknown, [np.inf]]))
    far = np.array([np.mean(unknown >= t) for t in thresholds])   # impostors accepted
    frr = np.array([np.mean(known < t) for t in thresholds])      # genuine rejected
    return far, frr, thresholds


def equal_error_rate(scores_known: np.ndarray, scores_unknown: np.ndarray) -> tuple[float, float]:
    """-> (eer, threshold): the threshold where false accepts and false rejects are closest."""
    far, frr, thresholds = det_curve(scores_known, scores_unknown)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(thresholds[i])
