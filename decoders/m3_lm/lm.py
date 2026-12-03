"""BONUS. Character n-gram language model for M3.

Purpose: score character sequences (n-gram, trained on a text corpus + the
         radio/demo word lists) so the beam search prefers plausible text.
         Interpolated Witten-Bell smoothing: every probability is defined and
         sums to 1 over the alphabet (space, A-Z, 0-9, . , ? / =).
Owner:   Youssef

Inputs:  training text, word list from vocab.py.
Outputs: CharLM with log_prob(context, next_char) (natural log).

CLI: python -m decoders.m3_lm.lm --out checkpoints/m3_lm.pkl [--texts 5000]
"""
from __future__ import annotations

import argparse
import math
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from common.morse import BLANK, CTC_VOCAB
from decoders.m3_lm.vocab import all_words
from sim.text import random_text

ALPHABET: list[str] = [c for c in CTC_VOCAB if c != BLANK]
DEFAULT_PATH = Path("checkpoints/m3_lm.pkl")


class CharLM:
    def __init__(self, order: int = 5) -> None:
        self.order = order
        self.counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._cache: dict[tuple[str, str], float] = {}

    def fit(self, texts: list[str]) -> "CharLM":
        for text in texts:
            padded = " " + " ".join(text.upper().split()) + " "
            for i in range(1, len(padded)):
                char = padded[i]
                for n in range(self.order):  # contexts of length 0..order-1
                    if i - n < 0:
                        break
                    self.counts[padded[i - n:i]][char] += 1
        self.counts = {h: dict(c) for h, c in self.counts.items()}  # plain dicts: picklable
        self._cache = {}
        return self

    def _prob(self, context: str, char: str) -> float:
        key = (context, char)
        if key in self._cache:
            return self._cache[key]
        # back off to the shorter context; the empty context backs off to uniform
        lower = 1.0 / len(ALPHABET) if context == "" else self._prob(context[1:], char)
        followers = self.counts.get(context)
        if not followers:
            p = lower
        else:
            total, distinct = sum(followers.values()), len(followers)
            p = (followers.get(char, 0) + distinct * lower) / (total + distinct)
        self._cache[key] = p
        return p

    def log_prob(self, context: str, next_char: str) -> float:
        """log P(next_char | last order-1 characters of context); start of text = space."""
        context = (" " + context)[-(self.order - 1):] if self.order > 1 else ""
        return math.log(self._prob(context, next_char))

    def __getstate__(self) -> dict:
        return {"order": self.order, "counts": self.counts}

    def __setstate__(self, state: dict) -> None:
        self.order, self.counts, self._cache = state["order"], state["counts"], {}


def training_texts(n_texts: int = 5000, seed: int = 0) -> list[str]:
    """Simulated traffic (same generator as the test texts) plus every word of the vocabulary."""
    rng = np.random.default_rng(seed)
    return [random_text(rng, float(rng.uniform(100, 600))) for _ in range(n_texts)] + all_words() * 5


def build_default_lm(order: int = 5, n_texts: int = 5000, seed: int = 0) -> CharLM:
    return CharLM(order).fit(training_texts(n_texts, seed))


def save_lm(lm: CharLM, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(lm, f)


def load_lm(path: Path = DEFAULT_PATH) -> CharLM:
    """Load a saved LM (only files you made: pickle runs code), or build and save the default."""
    path = Path(path)
    if not path.exists():
        lm = build_default_lm()
        save_lm(lm, path)
        return lm
    with open(path, "rb") as f:
        return pickle.load(f)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m decoders.m3_lm.lm")
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--order", type=int, default=5)
    parser.add_argument("--texts", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    save_lm(build_default_lm(args.order, args.texts, args.seed), args.out)
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
