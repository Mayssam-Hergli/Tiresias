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

import numpy as np
import pandas as pd

from alignment.dataset import SessionRecord


def is_simulated(keyer_id: str) -> bool:
    return keyer_id.startswith("SIM")


def leave_one_keyer_out(records: list[SessionRecord]) -> Iterator[tuple[str, list[SessionRecord], list[SessionRecord]]]:
    """Yield (held_out_keyer, train_records, test_records); no keyer in both.

    Each real keyer is held out in turn; simulated sessions always stay in
    training. With no real keyers, every (simulated) keyer takes its turn.
    """
    keyers = sorted({r.keyer_id for r in records})
    real = [k for k in keyers if not is_simulated(k)] or keyers
    for held_out in real:
        train = [r for r in records if r.keyer_id != held_out]
        test = [r for r in records if r.keyer_id == held_out]
        yield held_out, train, test


def train_val_split(records: list[SessionRecord], val_fraction: float = 0.1,
                    seed: int = 0) -> tuple[list[SessionRecord], list[SessionRecord]]:
    """Split by keyer (never one keyer on both sides), reproducibly."""
    keyers = sorted({r.keyer_id for r in records})
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(val_fraction * len(keyers)))) if len(keyers) > 1 else 0
    val_keyers = set(rng.choice(keyers, size=n_val, replace=False)) if n_val else set()
    return ([r for r in records if r.keyer_id not in val_keyers],
            [r for r in records if r.keyer_id in val_keyers])


def enrol_test_halves(labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split one recording at its time midpoint (on an element boundary) -> (enrol, test).

    The cut is the word gap closest to the midpoint (a letter gap if the text
    has no word gaps), so no letter is cut; the gap itself belongs to neither
    half and both halves are valid labels (first and last rows are marks).
    """
    labels = labels.reset_index(drop=True)
    if len(labels) < 3:
        raise ValueError("too few elements to split into two halves")
    middle = (labels["t_start_ms"].iloc[0] + labels["t_end_ms"].iloc[-1]) / 2
    for kind in ("gap_word", "gap_letter", "gap_symbol"):
        gaps = labels.index[labels["element"] == kind]
        if len(gaps):
            centres = (labels.loc[gaps, "t_start_ms"] + labels.loc[gaps, "t_end_ms"]) / 2
            cut = int(gaps[int(np.argmin(np.abs(centres.to_numpy() - middle)))])
            return labels.iloc[:cut].reset_index(drop=True), labels.iloc[cut + 1:].reset_index(drop=True)
    raise ValueError("no gap to split at")


def unknown_operator_rounds(keyers: list[str]) -> Iterator[tuple[str, list[str]]]:
    """Yield (unknown_keyer, enrolled_keyers) for each keyer in turn."""
    keyers = sorted(set(keyers))
    if len(keyers) < 2:
        raise ValueError("need at least two keyers: one unknown and one enrolled")
    for unknown in keyers:
        yield unknown, [k for k in keyers if k != unknown]
