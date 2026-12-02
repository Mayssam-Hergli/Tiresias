"""Evaluation metrics.

Purpose: every number in the report comes from here: CER, WER, latency,
         identification accuracy, EER.
Owner:   Youssef

Inputs:  reference / hypothesis texts; character end times vs emit times;
         true / predicted keyer IDs; known / unknown confidence scores.
Outputs: floats (and small dicts for latency stats).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from common.morse import BLANK, CTC_VOCAB

_ALLOWED = set(CTC_VOCAB) - {BLANK}


def normalize_text(text: str) -> str:
    """Uppercase, collapse whitespace, drop characters outside CTC_VOCAB."""
    kept = "".join(c for c in text.upper() if c in _ALLOWED or c.isspace())
    return " ".join(kept.split())


def edit_distance(reference: Sequence, hypothesis: Sequence) -> int:
    """Levenshtein distance between two sequences (characters, words, ...).

    One numpy pass per reference item: substitutions and deletions are
    vectorized, insertions are a running minimum (cur[j] = j + cummin(cur - j)).
    """
    codes: dict = {}
    ref = np.array([codes.setdefault(x, len(codes)) for x in reference], dtype=np.int64)
    hyp = np.array([codes.setdefault(x, len(codes)) for x in hypothesis], dtype=np.int64)
    if len(ref) == 0 or len(hyp) == 0:
        return int(max(len(ref), len(hyp)))
    j = np.arange(len(hyp) + 1)
    row = j.copy()
    for i, symbol in enumerate(ref, start=1):
        cur = np.empty_like(row)
        cur[0] = i
        cur[1:] = np.minimum(row[:-1] + (hyp != symbol), row[1:] + 1)
        row = j + np.minimum.accumulate(cur - j)
    return int(row[-1])


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate on normalized text: edit distance / reference length."""
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate on normalized text: word edit distance / reference word count."""
    ref, hyp = normalize_text(reference).split(), normalize_text(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def latency_ms(char_end_ms: np.ndarray, char_emit_ms: np.ndarray) -> dict[str, float]:
    """Delay from the end of a character's last element to the decoder emitting it.
    -> {'mean': ..., 'median': ..., 'p95': ...}"""
    raise NotImplementedError


def identification_accuracy(y_true: list[str], y_pred: list[str]) -> float:
    raise NotImplementedError


def eer(scores_known: np.ndarray, scores_unknown: np.ndarray) -> float:
    """Equal error rate; delegates to operator_id.eer.equal_error_rate."""
    raise NotImplementedError
