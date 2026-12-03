"""BONUS. M3 vocabulary for the character language model.

Purpose: word list the LM is biased toward: common radio abbreviations and the
         Tunisian demo words (the same lists the simulator keys, sim/text.py).
Owner:   Youssef

Inputs:  none (hand-written lists).
Outputs: RADIO_ABBREVIATIONS, DEMO_WORDS, and a combined word list for lm.py.
"""
from __future__ import annotations

from sim.text import COMMON_WORDS, DEMO_WORDS as SIM_DEMO_WORDS, HAM_WORDS

RADIO_ABBREVIATIONS: list[str] = list(HAM_WORDS)
DEMO_WORDS: list[str] = list(SIM_DEMO_WORDS)


def all_words() -> list[str]:
    """Every word the LM should know, without duplicates (order kept)."""
    return list(dict.fromkeys(RADIO_ABBREVIATIONS + DEMO_WORDS + list(COMMON_WORDS)))
