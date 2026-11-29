"""Key-state durations.

Purpose: binarize the envelope (with hysteresis) and convert it into a sequence
         of on/off run lengths in ms. This is what B0, B1, M1 and operator_id use.
Owner:   Mayssam

Inputs:  envelope (np.ndarray) at frame_rate_hz, thresholds.
Outputs: list of (is_on: bool, duration_ms: float) in time order.
"""
from __future__ import annotations

import numpy as np


def to_key_states(env: np.ndarray, threshold_on: float, threshold_off: float) -> np.ndarray:
    """Hysteresis threshold -> boolean key state per frame."""
    raise NotImplementedError


def run_lengths(states: np.ndarray, frame_rate_hz: float) -> list[tuple[bool, float]]:
    """Boolean frames -> [(is_on, duration_ms), ...]."""
    raise NotImplementedError


def remove_glitches(runs: list[tuple[bool, float]], min_ms: float = 10.0) -> list[tuple[bool, float]]:
    """Merge runs shorter than min_ms into their neighbors."""
    raise NotImplementedError
