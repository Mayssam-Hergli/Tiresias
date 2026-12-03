"""BONUS. CTC prefix beam search with a character LM (shallow fusion), incremental.

Purpose: replace M2's greedy CTC decoding with a prefix beam search that adds
         alpha * LM log-probability + beta per emitted character. Incremental:
         beams survive between chunks, and text is committed as soon as every
         beam agrees on it (their common prefix), then cut out of the beams so
         they never grow with the stream.
Owner:   Youssef

Inputs:  M2 log-probabilities (time, vocab), CharLM, beam settings.
Outputs: best text (str) and the surviving beams (for streaming).
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from common.morse import CTC_VOCAB
from decoders.m3_lm.lm import CharLM

NEG_INF = -math.inf


def logaddexp(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    m = max(a, b)
    return m + math.log1p(math.exp(-abs(a - b)))


class PrefixBeamSearch:
    """Beams: uncommitted suffix -> (log P ending in blank, log P ending in a symbol)."""

    def __init__(self, lm: CharLM | None = None, beam: int = 16, alpha: float = 0.5, beta: float = 1.0,
                 prune: float = -8.0) -> None:
        self.lm, self.beam, self.alpha, self.beta, self.prune = lm, beam, alpha, beta, prune
        self.committed = ""
        self.beams: dict[str, tuple[float, float]] = {"": (0.0, NEG_INF)}

    def _bonus(self, text: str, char: str) -> float:
        lm = self.alpha * self.lm.log_prob(text, char) if self.lm is not None else 0.0
        return lm + self.beta

    def _last(self, suffix: str) -> str:
        return suffix[-1] if suffix else (self.committed[-1] if self.committed else "")

    def step(self, log_probs: np.ndarray) -> None:
        """Advance over frames (time, vocab) of natural-log probabilities."""
        for frame in np.asarray(log_probs, dtype=np.float64):
            candidates = [k for k in np.flatnonzero(frame > self.prune) if k != 0]
            nxt: dict[str, list[float]] = defaultdict(lambda: [NEG_INF, NEG_INF])
            for suffix, (pb, pnb) in self.beams.items():
                total = logaddexp(pb, pnb)
                nxt[suffix][0] = logaddexp(nxt[suffix][0], total + frame[0])
                last = self._last(suffix)
                for k in candidates:
                    char, p = CTC_VOCAB[k], frame[k]
                    if char == " " and (last in ("", " ")):
                        continue  # no leading or double spaces
                    extended = suffix + char
                    bonus = self._bonus(self.committed + suffix, char)
                    if char == last:
                        nxt[suffix][1] = logaddexp(nxt[suffix][1], pnb + p)   # repeat, collapsed
                        nxt[extended][1] = logaddexp(nxt[extended][1], pb + p + bonus)
                    else:
                        nxt[extended][1] = logaddexp(nxt[extended][1], total + p + bonus)
            ranked = sorted(nxt.items(), key=lambda item: logaddexp(*item[1]), reverse=True)[: self.beam]
            self.beams = {suffix: (pb, pnb) for suffix, (pb, pnb) in ranked}

    def best(self) -> str:
        suffix = max(self.beams.items(), key=lambda item: logaddexp(*item[1]))[0]
        return self.committed + suffix

    def commit(self, margin: float = 8.0) -> str:
        """Move the prefix every plausible beam agrees on into `committed`; return the new text.

        Plausible = within `margin` nats of the best beam: very unlikely beams (kept only
        because nothing better fills the beam) must not block committing; beams that
        disagree with the committed text are dropped.
        """
        scores = {s: logaddexp(*sc) for s, sc in self.beams.items()}
        top = max(scores.values())
        plausible = [s for s, v in scores.items() if v >= top - margin]
        common = plausible[0]
        for s in plausible[1:]:
            while not s.startswith(common):
                common = common[:-1]
        if not common:
            return ""
        self.committed += common
        self.beams = {s[len(common):]: sc for s, sc in self.beams.items() if s.startswith(common)}
        return common


def ctc_prefix_beam_search(log_probs: np.ndarray, lm: CharLM | None = None, beam: int = 16,
                           alpha: float = 0.5, beta: float = 1.0) -> tuple[str, dict]:
    """Whole-sequence beam search: (best text, final beams)."""
    search = PrefixBeamSearch(lm, beam, alpha, beta)
    search.step(log_probs)
    return search.best().strip(), search.beams
