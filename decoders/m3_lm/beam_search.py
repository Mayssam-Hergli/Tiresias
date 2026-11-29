"""STRETCH. M3: CTC prefix beam search with LM shallow fusion.

STRETCH: only after the definition of done is reached, never after day 6.

Purpose: replace M2's greedy CTC decoding with a prefix beam search that adds
         alpha * LM score + beta * length bonus.
Owner:   TBD

Inputs:  M2 log-probabilities (time, vocab), CharLM, beam settings.
Outputs: best text (str) and the surviving beams (for streaming).
"""
from __future__ import annotations

import numpy as np

from decoders.m3_lm.lm import CharLM


def ctc_prefix_beam_search(log_probs: np.ndarray, lm: CharLM | None = None, beam: int = 16,
                           alpha: float = 0.5, beta: float = 1.0) -> tuple[str, list]:
    raise NotImplementedError
