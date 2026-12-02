"""B0: fixed-threshold Morse decoder (baseline).

Purpose: classify durations into dots/dashes/gaps with fixed thresholds derived
         from an assumed speed (PARIS timing), then map symbols to characters.
         The reference point every other decoder must beat.
Owner:   Mayssam (built by Youssef)

Inputs:  new durations [(is_on, duration_ms), ...] from dsp/durations.py, state.
Outputs: (text, state) per the decode() interface in decoders/base.py.
         Thresholds: mark < 2 units -> dot; gap < 2 units -> symbol gap,
         < 5 units -> letter gap, else word gap.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from common.morse import unit_ms as paris_unit_ms
from decoders.base import DecoderState, Durations
from decoders.timing import LetterAssembler

INPUT_KIND = "durations"


@dataclass
class B0State(DecoderState):
    wpm: float = 20.0
    assembler: LetterAssembler = field(default_factory=LetterAssembler)


def unit_ms(wpm: float) -> float:
    """Dot length in ms (PARIS standard: 1200 / wpm)."""
    return paris_unit_ms(wpm)


def classify(is_on: bool, duration_ms: float, unit: float) -> str:
    if is_on:
        return "dot" if duration_ms < 2 * unit else "dash"
    if duration_ms < 2 * unit:
        return "gap_symbol"
    return "gap_letter" if duration_ms < 5 * unit else "gap_word"


def classify_elements(durations: Durations, wpm: float = 20.0) -> list[str]:
    """-> ['dot', 'gap_symbol', 'dash', 'gap_letter', ...]"""
    unit = unit_ms(wpm)
    return [classify(on, d, unit) for on, d in durations]


def init_state(wpm: float = 20.0) -> B0State:
    return B0State(wpm=wpm)


def decode(durations: Durations, state: B0State | None) -> tuple[str, B0State]:
    state = state or init_state()
    unit = unit_ms(state.wpm)
    text = ""
    for on, duration in durations:
        text += state.assembler.push(classify(on, duration, unit))
        state.t_ms += duration
    return text, state
