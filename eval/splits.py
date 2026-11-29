"""Train/test splits.

Purpose: keep evaluation honest.
  - Decoding: leave-one-keyer-out over the real keyers (models are trained on
    synthetic data; anything tuned on real data never sees the held-out keyer).
  - Operator ID: the first half of each recording enrols, the second half
    tests; and each keyer in turn plays the "unknown operator" (removed from
    enrolment, its test half must be flagged unknown).
Owner:   Youssef

Inputs:  SessionRecord list (alignment/dataset.py), labels per session.
Outputs: iterators of (train, test) record lists; enrol/test label halves;
         (unknown_keyer, enrolled_keyers) rounds.
"""
from __future__ import annotations

from collections.abc import Iterator

import pandas as pd

from alignment.dataset import SessionRecord


def leave_one_keyer_out(records: list[SessionRecord]) -> Iterator[tuple[str, list[SessionRecord], list[SessionRecord]]]:
    """Yield (held_out_keyer, train_records, test_records); no keyer in both."""
    raise NotImplementedError


def enrol_test_halves(labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split one recording at its time midpoint (on an element boundary) -> (enrol, test)."""
    raise NotImplementedError


def unknown_operator_rounds(keyers: list[str]) -> Iterator[tuple[str, list[str]]]:
    """Yield (unknown_keyer, enrolled_keyers) for each keyer in turn."""
    raise NotImplementedError
