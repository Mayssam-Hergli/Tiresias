"""Evaluation metrics.

Purpose: every number in the report comes from here: CER, WER, latency,
         identification accuracy, EER.
Owner:   Youssef

Inputs:  reference / hypothesis texts; character end times vs emit times;
         true / predicted keyer IDs; known / unknown confidence scores.
Outputs: floats (and small dicts for latency stats).
"""
from __future__ import annotations

import numpy as np


def normalize_text(text: str) -> str:
    """Uppercase, collapse whitespace, drop characters outside CTC_VOCAB."""
    raise NotImplementedError


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate (jiwer.cer on normalized text)."""
    raise NotImplementedError


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate (jiwer.wer on normalized text)."""
    raise NotImplementedError


def latency_ms(char_end_ms: np.ndarray, char_emit_ms: np.ndarray) -> dict[str, float]:
    """Delay from the end of a character's last element to the decoder emitting it.
    -> {'mean': ..., 'median': ..., 'p95': ...}"""
    raise NotImplementedError


def identification_accuracy(y_true: list[str], y_pred: list[str]) -> float:
    raise NotImplementedError


def eer(scores_known: np.ndarray, scores_unknown: np.ndarray) -> float:
    """Equal error rate; delegates to operator_id.eer.equal_error_rate."""
    raise NotImplementedError
