"""Fist features.

Purpose: describe how someone keys (not what they key): dot/dash ratio, gap
         timing, jitter, speed, computed over a window of elements.
Owner:   Mayssam

Inputs:  labels DataFrame (element, t_start_ms, t_end_ms) or classified
         durations from a decoder.
Outputs: feature vector (dict / np.ndarray) with names in FEATURE_NAMES.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# TODO: finalize the list
FEATURE_NAMES: list[str] = [
    "wpm",
    "dash_dot_ratio",
    "gap_symbol_ratio",
    "gap_letter_ratio",
    "gap_word_ratio",
    "dot_jitter",
    "dash_jitter",
    "gap_jitter",
    "speed_drift",
]


def extract_fist_features(elements: pd.DataFrame) -> dict[str, float]:
    raise NotImplementedError


def windowed_features(elements: pd.DataFrame, window_elements: int = 60,
                      hop_elements: int = 20) -> pd.DataFrame:
    """One feature row per sliding window (training samples / live updates)."""
    raise NotImplementedError
