"""Real-time pipeline.

Purpose: stream the mic through the DSP front end, run the selected decoder via
         the shared decode() interface (decoders/base.py) and operator ID, and
         publish results to the dashboard. Any of b0/b1/m1/m2 plugs in the same
         way: audio decoders get raw chunks, duration decoders get new durations.
Owner:   Mayssam

Inputs:  live microphone audio (sounddevice, 8 kHz mono), decoder name
         (b0 / b1 / m1 / m2), model checkpoints.
Outputs: LiveState updates: spectrogram column, envelope frames, decoded text,
         operator ID (or "unknown").
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SAMPLE_RATE = 8_000
BLOCK_SIZE = 160  # 20 ms


@dataclass
class LiveState:
    spectrogram_col: np.ndarray | None = None
    envelope: np.ndarray | None = None
    text: str = ""
    operator: str = "unknown"
    extra: dict = field(default_factory=dict)


class LivePipeline:
    def __init__(self, decoder: str = "b1", device: int | str | None = None) -> None:
        """decoder: name in decoders.base.REGISTRY."""
        raise NotImplementedError

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        """sounddevice callback: copy the block into a queue, nothing heavy here."""
        raise NotImplementedError

    def step(self) -> LiveState:
        """Process queued audio: frontend -> decode(x, state) -> operator ID."""
        raise NotImplementedError

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError
