"""Envelope extraction.

Purpose: turn the tone into a smooth envelope at the contract frame rate
         (200 frames/s, frame i centred at 5 i + 10 ms). 'goertzel' (default in
         the front end) measures the tone directly in each 20 ms Hann frame;
         'rectify_lowpass' and 'hilbert' work on band-passed audio.
Owner:   Mayssam (built by Youssef)

Inputs:  audio (8 kHz) - band-passed for 'rectify_lowpass' / 'hilbert' - and,
         for 'goertzel', the tone frequency.
Outputs: envelope at frame rate (np.ndarray, 5 ms hop = 200 frames/s) and that frame rate (Hz).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import hilbert

from dsp.goertzel import DEFAULT_TONE_HZ, FRAME_LEN, frame_signal, goertzel_frames

SAMPLE_RATE = 8_000
HOP = 40  # 5 ms
METHODS = ("goertzel", "rectify_lowpass", "hilbert")


def envelope(x: np.ndarray, method: str = "rectify_lowpass", smoothing_ms: float = 5.0,
             sample_rate: int = SAMPLE_RATE, hop: int = HOP,
             tone_hz: float = DEFAULT_TONE_HZ) -> tuple[np.ndarray, float]:
    """Envelope on the contract frames. Returns (envelope, frame_rate_hz).

    'rectify_lowpass': mean |x| over each 20 ms frame (x should be band-passed);
    'hilbert': mean |analytic signal| over each frame; 'goertzel': tone magnitude
    at tone_hz. Each value is in units of sine amplitude. smoothing_ms adds a
    moving average over frames (0 = none).
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    x = np.asarray(x, dtype=np.float64)
    if method == "goertzel":
        env = goertzel_frames(x, tone_hz, FRAME_LEN, hop, sample_rate)
    else:
        magnitude = np.abs(x) * (np.pi / 2) if method == "rectify_lowpass" else np.abs(hilbert(x))
        env = frame_signal(magnitude, FRAME_LEN, hop).mean(axis=1)
    frame_rate = sample_rate / hop
    width = int(round(smoothing_ms / 1000.0 * frame_rate))
    if width > 1 and len(env) >= width:
        env = np.convolve(env, np.ones(width) / width, mode="same")
    return env, frame_rate
