"""Shared pieces of the duration decoders (B0, B1): letter assembly and 1-D k-means.

Purpose: turn classified elements into text incrementally, the same way for
         every duration decoder: a letter is emitted when the gap after it is a
         letter or word gap, a space when a word gap arrives (never at the
         start, never doubled). Unknown mark patterns are dropped (decoders
         only output CTC_VOCAB characters).
Owner:   Youssef

Inputs:  element names ('dot', 'dash', 'gap_symbol', 'gap_letter', 'gap_word').
Outputs: newly decoded text.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.morse import CODE_TO_CHAR


@dataclass
class LetterAssembler:
    code: str = ""             # dots/dashes of the letter being keyed
    emitted_any: bool = False
    last_was_space: bool = True

    def _letter(self) -> str:
        char = CODE_TO_CHAR.get(self.code, "")
        self.code = ""
        if char:
            self.emitted_any, self.last_was_space = True, False
        return char

    def push(self, element: str) -> str:
        """Add one element; return the text it completes (may be '')."""
        if element == "dot":
            self.code += "."
        elif element == "dash":
            self.code += "-"
        elif element == "gap_letter":
            return self._letter()
        elif element == "gap_word":
            text = self._letter()
            if self.emitted_any and not self.last_was_space:
                self.last_was_space = True
                return text + " "
            return text
        return ""

    def flush(self) -> str:
        """End of stream: emit the letter in progress."""
        return self._letter()


def kmeans_1d(x: np.ndarray, centres: np.ndarray, iterations: int = 20) -> np.ndarray:
    """Plain 1-D k-means from the given initial centres; returns sorted centres."""
    centres = np.sort(np.asarray(centres, dtype=np.float64))
    for _ in range(iterations):
        label = np.searchsorted((centres[1:] + centres[:-1]) / 2, x)
        new = np.array([x[label == k].mean() if np.any(label == k) else centres[k]
                        for k in range(len(centres))])
        if np.allclose(new, centres):
            break
        centres = np.sort(new)
    return centres


def best_kmeans_1d(x: np.ndarray, inits: list[np.ndarray]) -> np.ndarray | None:
    """k-means from several starts; the solution with every cluster used and the lowest SSE.

    One start is not enough: a fist with very long letter gaps puts them next
    to the nominal word-gap start and leaves the letter cluster empty.
    """
    best, best_sse = None, np.inf
    for init in inits:
        centres = kmeans_1d(x, init)
        label = np.searchsorted((centres[1:] + centres[:-1]) / 2, x)
        if len(np.unique(label)) < len(centres):
            continue
        sse = float(np.sum((x - centres[label]) ** 2))
        if sse < best_sse:
            best, best_sse = centres, sse
    return best
