"""Random texts for simulated sessions.

Purpose: a mix of what our keyers will actually send: common English words,
         ham radio abbreviations and call signs, random 5-character groups,
         and the demo words (ASSLEMA, INSAT, TUNIS, TIRESIAS), with a little
         punctuation, so decoders see realistic and unpredictable text.
Owner:   Youssef

Inputs:  np.random.Generator, a target length in dot units.
Outputs: normalized text (only characters of the CTC vocabulary).
"""
from __future__ import annotations

import numpy as np

from common.morse import normalize_text, text_to_elements, total_units

COMMON_WORDS: tuple[str, ...] = (
    "THE", "AND", "FOR", "ARE", "BUT", "NOT", "YOU", "ALL", "ANY", "CAN", "HAD", "HER", "WAS",
    "ONE", "OUR", "OUT", "DAY", "GET", "HAS", "HIM", "HOW", "MAN", "NEW", "NOW", "OLD", "SEE",
    "TWO", "WAY", "WHO", "BOY", "DID", "ITS", "LET", "PUT", "SAY", "SHE", "TOO", "USE", "THAT",
    "WITH", "HAVE", "THIS", "WILL", "YOUR", "FROM", "THEY", "KNOW", "WANT", "BEEN", "GOOD",
    "MUCH", "SOME", "TIME", "VERY", "WHEN", "COME", "HERE", "JUST", "LIKE", "LONG", "MAKE",
    "MANY", "MORE", "ONLY", "OVER", "SUCH", "TAKE", "THAN", "THEM", "WELL", "WERE", "QUICK",
    "BROWN", "FOX", "JUMPS", "LAZY", "DOG", "RADIO", "SIGNAL", "NOISE", "WORLD", "HELLO",
    "MORSE", "CODE", "LISTEN", "SOUND", "WATER", "SUN", "SEA", "CITY", "NIGHT", "LIGHT",
)
HAM_WORDS: tuple[str, ...] = (
    "CQ", "DE", "K", "KN", "AR", "SK", "BK", "R", "73", "88", "RST", "599", "579", "5NN", "QTH",
    "QSL", "QRZ", "QRM", "QRN", "QSB", "QSO", "QRP", "QSY", "TU", "UR", "FB", "OM", "YL", "WX",
    "ANT", "RIG", "PWR", "HR", "ES", "GM", "GA", "GE", "GN", "NAME", "OP", "AGN", "PSE", "TNX",
    "CUL", "DX", "HI", "CPY", "SRI", "HW",
)
DEMO_WORDS: tuple[str, ...] = ("ASSLEMA", "INSAT", "TUNIS", "TIRESIAS")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"

# Probability of each kind of word.
WORD_KINDS: tuple[tuple[str, float], ...] = (
    ("common", 0.40), ("ham", 0.25), ("group", 0.12), ("demo", 0.10), ("call", 0.08),
    ("number", 0.05),
)


def call_sign(rng: np.random.Generator) -> str:
    """A plausible call sign, often Tunisian (3V), sometimes portable (/P)."""
    prefix = "3V" if rng.random() < 0.4 else (
        rng.choice(list(LETTERS)) + (rng.choice(list(LETTERS)) if rng.random() < 0.5 else ""))
    suffix = "".join(rng.choice(list(LETTERS), size=int(rng.integers(1, 4))))
    call = f"{prefix}{rng.integers(0, 10)}{suffix}"
    return call + "/P" if rng.random() < 0.1 else call


def five_group(rng: np.random.Generator) -> str:
    """A random 5-character group, letters only most of the time."""
    alphabet = list(LETTERS + DIGITS) if rng.random() < 0.3 else list(LETTERS)
    return "".join(rng.choice(alphabet, size=5))


def random_word(rng: np.random.Generator) -> str:
    kinds, probs = zip(*WORD_KINDS)
    kind = rng.choice(kinds, p=probs)
    if kind == "common":
        return str(rng.choice(COMMON_WORDS))
    if kind == "ham":
        return str(rng.choice(HAM_WORDS))
    if kind == "group":
        return five_group(rng)
    if kind == "demo":
        return str(rng.choice(DEMO_WORDS))
    if kind == "call":
        return call_sign(rng)
    return str(rng.integers(0, 1000))


def random_text(rng: np.random.Generator, target_units: float) -> str:
    """Words (with occasional punctuation) until the nominal length reaches target_units.

    Always at least one word, so a slow fist can overshoot the target.
    """
    words: list[str] = []
    while not words or total_units(text_to_elements(" ".join(words))) < target_units:
        word = random_word(rng)
        roll = rng.random()
        if roll < 0.04:
            word += "?"
        elif roll < 0.07:
            word += "."
        elif roll < 0.09:
            word += ","
        elif roll < 0.11 and words:
            words.append("=")  # BT, a separator in ham traffic
        words.append(word)
    return normalize_text(" ".join(words))
