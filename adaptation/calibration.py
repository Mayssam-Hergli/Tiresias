"""BONUS. Calibration-phrase rescaling.

BONUS: only once the definition of done is reached, never after day 6.

Purpose: a new keyer keys a known calibration phrase; estimate their unit,
         dash/dot ratio and gap stretches, then rescale their durations to a
         nominal fist before decoding (B1, M1).
Owner:   TBD

Inputs:  durations of the calibration phrase + the phrase text.
Outputs: FistScaling, and rescaled durations for later input.
"""
from __future__ import annotations

from dataclasses import dataclass

from decoders.base import Durations


@dataclass
class FistScaling:
    unit_ms: float = 60.0
    dash_scale: float = 1.0
    gap_symbol_scale: float = 1.0
    gap_letter_scale: float = 1.0
    gap_word_scale: float = 1.0


def estimate_scaling(durations: Durations, phrase: str) -> FistScaling:
    raise NotImplementedError


def rescale(durations: Durations, scaling: FistScaling) -> Durations:
    raise NotImplementedError
