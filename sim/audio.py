"""Synthetic audio for a simulated session.

Purpose: render key-down intervals as a buzzer-like square-wave tone, then
         degrade it with noise and reverb to resemble a laptop mic recording.
Owner:   Youssef

Inputs:  labels DataFrame (element, t_start_ms, t_end_ms), tone frequency, SNR,
         reverb settings.
Outputs: mono float audio at 8 kHz (np.ndarray), written as WAV by generate.py.
         Note: at 8 kHz, square-wave harmonics above 4 kHz alias; band-limit
         the square wave (e.g. sum of odd harmonics below Nyquist).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SAMPLE_RATE = 8_000


def synthesize_tone(labels: pd.DataFrame, duration_s: float, tone_hz: float = 700.0,
                    square: bool = True, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Band-limited square (or sine) tone during dots/dashes, with short attack/decay ramps."""
    raise NotImplementedError


def add_noise(audio: np.ndarray, snr_db: float, kind: str = "white",
              rng: np.random.Generator | None = None) -> np.ndarray:
    """Add noise at a given SNR. kind: 'white', 'pink', 'babble', 'tone' (interferer), ... (TODO)."""
    raise NotImplementedError


def add_reverb(audio: np.ndarray, rt60_s: float = 0.3, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Convolve with a synthetic exponential-decay room impulse response."""
    raise NotImplementedError
