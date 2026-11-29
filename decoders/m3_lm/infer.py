"""STRETCH. M3 inference behind the shared decode() interface.

STRETCH: only after the definition of done is reached, never after day 6.

Purpose: M2 acoustic model + CharLM beam search, streaming.
Owner:   TBD

Inputs:  new audio chunk (np.ndarray, 8 kHz mono float32), state.
Outputs: (text, state) per decoders/base.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from decoders.base import DecoderState

INPUT_KIND = "audio"


@dataclass
class M3State(DecoderState):
    m2_state: object | None = None
    lm: object | None = None
    beams: list = field(default_factory=list)


def init_state(**config) -> M3State:
    raise NotImplementedError


def decode(audio: np.ndarray, state: M3State | None) -> tuple[str, M3State]:
    raise NotImplementedError
