"""STRETCH. M3 character language model.

STRETCH: only after the definition of done is reached, never after day 6.

Purpose: score character sequences (n-gram, trained on a text corpus + the
         vocab.py word list) for shallow fusion in beam search.
Owner:   TBD

Inputs:  training text, word list from vocab.py.
Outputs: CharLM with log_prob(next_char | context).
"""
from __future__ import annotations


class CharLM:
    def __init__(self, order: int = 4) -> None:
        raise NotImplementedError

    def fit(self, texts: list[str]) -> "CharLM":
        raise NotImplementedError

    def log_prob(self, context: str, next_char: str) -> float:
        raise NotImplementedError
