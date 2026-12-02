"""Shared decoder interface: decode(audio_or_durations, state) -> (text, state).

Purpose: one contract for every decoder (B0, B1, M1, M2, and stretch B2, M3) so
         live/stream.py and eval/ can swap them without special cases.
         See docs/data_format.md, "decode() interface". Change only together.
Owner:   Mayssam + Youssef (shared contract)

Inputs:  audio_or_durations: a new audio chunk (np.ndarray, 8 kHz mono float32)
         for INPUT_KIND == "audio" decoders (M2, M3), or new durations
         [(is_on, duration_ms), ...] from dsp/durations.py for
         INPUT_KIND == "durations" decoders (B0, B1, B2, M1);
         state: the state returned by the previous call, or None on the first call.
Outputs: (text, state): text = characters newly decoded by this call (may be "");
         state = updated decoder state for the next call.

Each decoder module must define:
    INPUT_KIND: Literal["audio", "durations"]
    def init_state(**config) -> DecoderState
    def decode(audio_or_durations, state) -> tuple[str, DecoderState]
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType
from typing import Literal, Protocol, Union

import numpy as np

from common.morse import CTC_VOCAB  # noqa: F401  re-exported: 43 symbols, see docs/data_format.md

Durations = list[tuple[bool, float]]
DecoderInput = Union[np.ndarray, Durations]
InputKind = Literal["audio", "durations"]

# name -> module path; every module follows the contract above
REGISTRY: dict[str, str] = {
    "b0": "decoders.b0_threshold",
    "b1": "decoders.b1_adaptive",
    "m1": "decoders.m1_bigru_ctc.infer",
    "m2": "decoders.m2_cnn_gru_ctc.infer",
    "b2": "decoders.b2_hsmm.infer",   # STRETCH
    "m3": "decoders.m3_lm.infer",     # STRETCH
}


@dataclass
class DecoderState:
    """Base state; each decoder subclasses it with its own fields."""
    t_ms: float = 0.0  # stream time consumed so far


class DecodeFn(Protocol):
    def __call__(self, audio_or_durations: DecoderInput,
                 state: DecoderState | None) -> tuple[str, DecoderState]: ...


def get_decoder(name: str) -> ModuleType:
    """Import and return the decoder module for 'b0', 'b1', 'm1', 'm2' (or 'b2', 'm3')."""
    if name not in REGISTRY:
        raise KeyError(f"unknown decoder {name!r}; choose from {sorted(REGISTRY)}")
    module = importlib.import_module(REGISTRY[name])
    check_contract(module)
    return module


def check_contract(module: ModuleType) -> None:
    """Assert the module defines INPUT_KIND, init_state and decode."""
    name = getattr(module, "__name__", repr(module))
    if getattr(module, "INPUT_KIND", None) not in ("audio", "durations"):
        raise TypeError(f"{name}: INPUT_KIND must be 'audio' or 'durations'")
    for function in ("init_state", "decode"):
        if not callable(getattr(module, function, None)):
            raise TypeError(f"{name}: missing {function}()")
