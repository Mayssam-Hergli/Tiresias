"""STRETCH. B2 model: hidden semi-Markov model of Morse keying.

STRETCH: only after the definition of done is reached, never after day 6.

Purpose: states = dot, dash, gap_symbol, gap_letter, gap_word, each with an
         explicit duration distribution (scaled by the keyer's unit), and
         transitions constrained by the Morse table.
Owner:   TBD

Inputs:  training durations (synthetic labels) to fit duration distributions.
Outputs: HSMM parameters (duration pdfs per state, transition matrix).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class HSMMParams:
    states: tuple[str, ...] = ("dot", "dash", "gap_symbol", "gap_letter", "gap_word")
    transitions: np.ndarray | None = None
    duration_params: dict | None = None  # per state, e.g. log-normal (mu, sigma) in units


def fit(durations_and_labels) -> HSMMParams:
    raise NotImplementedError


def duration_log_likelihood(params: HSMMParams, state: str, duration_ms: float, unit_ms: float) -> float:
    raise NotImplementedError
