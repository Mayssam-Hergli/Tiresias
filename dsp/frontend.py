"""DSP front end: chains Goertzel -> bandpass -> AGC -> envelope -> durations, plus STFT.

Purpose: one entry point from raw audio to durations and spectrogram, offline
         and streaming.
Owner:   Mayssam

Inputs:  mono float audio at 8 kHz (whole file or live chunks), FrontendConfig.
Outputs: FrontendOutput: tracked tone (Hz), envelope + frame rate, durations
         [(is_on, duration_ms), ...], STFT magnitude (20 ms window, 5 ms hop)
         for the dashboard and M2.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SAMPLE_RATE = 8_000


@dataclass
class FrontendConfig:
    sample_rate: int = SAMPLE_RATE
    window_ms: float = 20.0        # 160 samples at 8 kHz
    hop_ms: float = 5.0            # 40 samples at 8 kHz -> 200 frames/s
    tone_search_hz: tuple[float, float] = (500.0, 900.0)
    bandwidth_hz: float = 100.0
    smoothing_ms: float = 5.0
    min_run_ms: float = 10.0


@dataclass
class FrontendOutput:
    tone_hz: float
    envelope: np.ndarray
    frame_rate_hz: float
    durations: list[tuple[bool, float]] = field(default_factory=list)
    spectrogram: np.ndarray | None = None  # (freq_bins, frames), log-magnitude


def stft(audio: np.ndarray, window_ms: float = 20.0, hop_ms: float = 5.0,
         sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Log-magnitude STFT, shape (freq_bins, frames). Shared with decoders/m2."""
    raise NotImplementedError


def run_frontend(audio: np.ndarray, config: FrontendConfig | None = None) -> FrontendOutput:
    """Offline: process a whole recording."""
    raise NotImplementedError


class StreamingFrontend:
    """Live: feed audio chunks, get new envelope/STFT frames and completed durations."""

    def __init__(self, config: FrontendConfig | None = None) -> None:
        raise NotImplementedError

    def process(self, chunk: np.ndarray) -> FrontendOutput:
        raise NotImplementedError
