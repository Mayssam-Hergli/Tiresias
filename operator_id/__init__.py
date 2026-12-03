"""Operator identification from the keyer's fist. Owner: Mayssam (built by Youssef).

Entry point used by live/stream.py and eval/ (docs/data_format.md):
    keyer_id, confidence = identify(durations, model)
"""
from __future__ import annotations

import numpy as np

from operator_id.features import classify_durations, extract_fist_features
from operator_id.train import OperatorModel, known_scores, load_model
from operator_id.unknown import UNKNOWN

MIN_MARKS = 20

__all__ = ["identify", "load_model", "OperatorModel", "UNKNOWN"]


def identify(durations: list[tuple[bool, float]], model: OperatorModel) -> tuple[str, float]:
    """Enrolled keyer ID or "unknown", and a confidence in [0, 1]: how close the fist is to
    the predicted keyer's enrolment (the score the unknown threshold was calibrated on)."""
    elements = classify_durations(durations)
    if (elements["element"].isin(["dot", "dash"])).sum() < MIN_MARKS:
        return UNKNOWN, 0.0
    features = extract_fist_features(elements)
    x = np.array([[features[name] for name in model.feature_names]], dtype=float)
    keyer = model.classes[int(model.classifier.predict_proba(x)[0].argmax())]
    confidence = float(known_scores(x, [keyer], model.class_stats)[0])
    return (keyer if confidence >= model.threshold else UNKNOWN), confidence
