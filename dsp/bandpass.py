"""Bandpass filter around the tracked tone.

Purpose: remove everything outside a narrow band around the keying tone.
Owner:   Mayssam

Inputs:  mono float audio (8 kHz), center frequency (Hz), bandwidth (Hz).
Outputs: filtered audio (np.ndarray); filter coefficients (SOS); a stateful
         version for chunk-by-chunk streaming.
"""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 8_000


def design_bandpass(center_hz: float, bandwidth_hz: float = 100.0, order: int = 4,
                    sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Return second-order sections (scipy.signal.butter, output='sos')."""
    raise NotImplementedError


def apply_bandpass(audio: np.ndarray, sos: np.ndarray, zero_phase: bool = False) -> np.ndarray:
    """Offline filtering (zero_phase=True only for offline analysis)."""
    raise NotImplementedError


class BandpassStream:
    """Causal bandpass that keeps filter state between chunks (for live/)."""

    def __init__(self, sos: np.ndarray) -> None:
        raise NotImplementedError

    def process(self, chunk: np.ndarray) -> np.ndarray:
        raise NotImplementedError
