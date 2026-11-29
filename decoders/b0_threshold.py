"""B0: fixed-threshold Morse decoder (baseline).

Purpose: classify durations into dots/dashes/gaps with fixed thresholds derived
         from an assumed speed, then map symbols to characters.
Owner:   Mayssam

Inputs:  new durations [(is_on, duration_ms), ...] from dsp/durations.py, state.
Outputs: (text, state) per the decode() interface in decoders/base.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from decoders.base import DecoderState, Durations

INPUT_KIND = "durations"

# TODO: fill the Morse table (shared by B0, B1, B2; could move to decoders/morse.py)
MORSE_TABLE: dict[str, str] = {}


@dataclass
class B0State(DecoderState):
    wpm: float = 20.0
    symbol_buffer: str = ""                     # dots/dashes of the current letter
    pending: Durations = field(default_factory=list)


def unit_ms(wpm: float) -> float:
    """Dot length in ms (PARIS standard: 1200 / wpm)."""
    raise NotImplementedError


def classify_elements(durations: Durations, wpm: float = 20.0) -> list[str]:
    """-> ['dot', 'gap_symbol', 'dash', 'gap_letter', ...]"""
    raise NotImplementedError


def init_state(wpm: float = 20.0) -> B0State:
    raise NotImplementedError


def decode(durations: Durations, state: B0State | None) -> tuple[str, B0State]:
    raise NotImplementedError
