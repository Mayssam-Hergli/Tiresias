"""Tests for eval/metrics.py: text normalization, edit distance, CER, WER."""
from __future__ import annotations

import numpy as np
import pytest

from eval import metrics


def reference_distance(a: str, b: str) -> int:
    """Textbook O(n m) Levenshtein, to check the vectorized one."""
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, start=1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


@pytest.mark.parametrize("a, b, expected", [
    ("kitten", "sitting", 3), ("", "", 0), ("", "abc", 3), ("abc", "", 3), ("same", "same", 0),
    ("CQ CQ DE K03", "CQ DE K03", 3),
])
def test_edit_distance_known_cases(a: str, b: str, expected: int) -> None:
    assert metrics.edit_distance(a, b) == expected


def test_edit_distance_matches_the_textbook_algorithm() -> None:
    rng = np.random.default_rng(0)
    for _ in range(300):
        a = "".join(rng.choice(list("ABC "), size=int(rng.integers(0, 25))))
        b = "".join(rng.choice(list("ABC "), size=int(rng.integers(0, 25))))
        assert metrics.edit_distance(a, b) == reference_distance(a, b)


def test_normalize_cer_wer() -> None:
    assert metrics.normalize_text("  cq de\tk03 @#  ") == "CQ DE K03"
    assert metrics.cer("CQ DE K03", "cq de k03") == 0.0
    assert metrics.cer("ABCD", "ABXD") == pytest.approx(0.25)
    assert metrics.cer("", "") == 0.0 and metrics.cer("", "A") == 1.0
    assert metrics.wer("CQ CQ DE K03", "CQ DE K03") == pytest.approx(0.25)
