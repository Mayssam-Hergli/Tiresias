"""Bandpass filter around the tracked tone.

Purpose: remove everything outside a narrow band around the keying tone (used
         by the 'rectify_lowpass' / 'hilbert' envelopes and to show or play the
         filtered audio; the default front end measures the tone with Goertzel).
Owner:   Mayssam (built by Youssef)

Inputs:  mono float audio (8 kHz), center frequency (Hz), bandwidth (Hz).
Outputs: filtered audio (np.ndarray); filter coefficients (SOS); a stateful
         version for chunk-by-chunk streaming.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt

SAMPLE_RATE = 8_000


def design_bandpass(center_hz: float, bandwidth_hz: float = 100.0, order: int = 4,
                    sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Butterworth band-pass, center +/- bandwidth/2, as second-order sections."""
    low = max(center_hz - bandwidth_hz / 2, 1.0)
    high = min(center_hz + bandwidth_hz / 2, sample_rate / 2 - 1.0)
    return butter(order, [low, high], btype="bandpass", output="sos", fs=sample_rate)


def apply_bandpass(audio: np.ndarray, sos: np.ndarray, zero_phase: bool = False) -> np.ndarray:
    """Offline filtering (zero_phase=True only for offline analysis: it is not causal)."""
    audio = np.asarray(audio, dtype=np.float64)
    return sosfiltfilt(sos, audio) if zero_phase else sosfilt(sos, audio)


class BandpassStream:
    """Causal bandpass that keeps filter state between chunks (for live/)."""

    def __init__(self, sos: np.ndarray) -> None:
        self.sos = sos
        self._zi = sosfilt_zi(sos) * 0.0  # start from rest

    def process(self, chunk: np.ndarray) -> np.ndarray:
        out, self._zi = sosfilt(self.sos, np.asarray(chunk, dtype=np.float64), zi=self._zi)
        return out
