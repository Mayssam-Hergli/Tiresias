"""STRETCH. B2 inference behind the shared decode() interface.

STRETCH: only after the definition of done is reached, never after day 6.

Purpose: plug the HSMM + Viterbi decoder into live/stream.py and eval/.
Owner:   TBD

Inputs:  new durations [(is_on, duration_ms), ...], state.
Outputs: (text, state) per decoders/base.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from decoders.base import DecoderState, Durations

INPUT_KIND = "durations"


@dataclass
class B2State(DecoderState):
    params: object | None = None
    unit_ms: float = 60.0
    window: Durations = field(default_factory=list)


def init_state(**config) -> B2State:
    raise NotImplementedError


def decode(durations: Durations, state: B2State | None) -> tuple[str, B2State]:
    raise NotImplementedError
