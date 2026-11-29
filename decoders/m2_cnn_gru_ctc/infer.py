"""M2 inference: audio chunk -> STFT -> text, streaming, behind decode().

Purpose: load a trained M2 checkpoint and decode audio chunk by chunk, carrying
         the STFT buffer, GRU hidden state and last CTC symbol between calls.
Owner:   Youssef

Inputs:  new audio chunk (np.ndarray, 8 kHz mono float32), state.
Outputs: (text, state) per decoders/base.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from decoders.base import DecoderState

INPUT_KIND = "audio"
SAMPLE_RATE = 8_000


@dataclass
class M2State(DecoderState):
    model: torch.nn.Module | None = None
    hidden: torch.Tensor | None = None       # GRU hidden state
    audio_tail: np.ndarray | None = None     # samples not yet covered by a full STFT frame
    last_symbol: int = 0                     # for CTC repeat collapsing across chunks


def compute_spectrogram(audio: np.ndarray, tone_hz: float | None = None,
                        sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """dsp.frontend.stft (20 ms / 5 ms), cropped to a band around the tone. Shape (freq, time)."""
    raise NotImplementedError


def load_model(checkpoint: Path, device: str = "cpu") -> torch.nn.Module:
    raise NotImplementedError


def init_state(checkpoint: Path = Path("checkpoints/m2.pt"), device: str = "cpu") -> M2State:
    raise NotImplementedError


def decode(audio: np.ndarray, state: M2State | None) -> tuple[str, M2State]:
    raise NotImplementedError
