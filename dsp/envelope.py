"""Envelope extraction.

Purpose: turn the (filtered, gain-controlled) tone into a smooth on/off envelope.
Owner:   Mayssam

Inputs:  audio (8 kHz) or per-frame tone power, smoothing time constant.
Outputs: envelope at frame rate (np.ndarray, 5 ms hop = 200 frames/s) and that frame rate (Hz).
"""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 8_000
HOP = 40  # 5 ms


def envelope(x: np.ndarray, method: str = "rectify_lowpass", smoothing_ms: float = 5.0,
             sample_rate: int = SAMPLE_RATE, hop: int = HOP) -> tuple[np.ndarray, float]:
    """method: 'rectify_lowpass' or 'hilbert'. Returns (envelope, frame_rate_hz)."""
    raise NotImplementedError
