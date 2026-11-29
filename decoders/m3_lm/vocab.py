"""STRETCH. M3 vocabulary for the character language model.

STRETCH: only after the definition of done is reached, never after day 6.

Purpose: word list the LM is biased toward: common radio abbreviations and the
         Tunisian demo words.
Owner:   TBD

Inputs:  none (hand-written lists).
Outputs: RADIO_ABBREVIATIONS, DEMO_WORDS, and a combined word list for lm.py.
"""
from __future__ import annotations

# TODO: complete (e.g. CQ, DE, K, SK, AR, BT, 73, 88, QTH, QSL, QRZ, RST, TU, UR, FB, OM ...)
RADIO_ABBREVIATIONS: list[str] = []

# TODO: Tunisian demo words (the words we key during the demo)
DEMO_WORDS: list[str] = []


def all_words() -> list[str]:
    raise NotImplementedError
