"""STRETCH. B2: Viterbi decoding over the HSMM.

STRETCH: only after the definition of done is reached, never after day 6.

Purpose: find the most likely element sequence (and so characters) for a run of
         durations; online version uses a fixed lag.
Owner:   TBD

Inputs:  durations [(is_on, duration_ms), ...], HSMMParams, unit estimate.
Outputs: best element sequence (list[str]) and its log-likelihood.
"""
from __future__ import annotations

from decoders.b2_hsmm.model import HSMMParams
from decoders.base import Durations


def viterbi(durations: Durations, params: HSMMParams, unit_ms: float) -> tuple[list[str], float]:
    raise NotImplementedError


def viterbi_fixed_lag(durations: Durations, params: HSMMParams, unit_ms: float, lag: int = 10) -> list[str]:
    raise NotImplementedError
