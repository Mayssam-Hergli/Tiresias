"""Tests for eval/splits.py: leave-one-keyer-out, train/val by keyer, enrol/test halves, unknown rounds."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from alignment.dataset import SessionRecord
from common.formats import labels_text, validate_labels
from eval import splits
from sim.fist import FistParams, simulate_keying


def record(keyer: str, session: str = "S01") -> SessionRecord:
    condition = "sim" if keyer.startswith("SIM") else "quiet"
    base = f"{keyer}_{session}_{condition}"
    return SessionRecord(base, keyer, session, condition, "E", Path(f"{base}.wav"), Path(f"{base}.csv"),
                         Path(f"{base}.labels.csv"), {})


RECORDS = [record("K01"), record("K01", "S02"), record("K02"), record("K03"), record("SIM0001"), record("SIM0002")]


def test_leave_one_keyer_out_holds_out_each_real_keyer_and_keeps_sims_in_training() -> None:
    rounds = list(splits.leave_one_keyer_out(RECORDS))
    assert [k for k, _, _ in rounds] == ["K01", "K02", "K03"]
    for keyer, train, test in rounds:
        assert {r.keyer_id for r in test} == {keyer}
        assert keyer not in {r.keyer_id for r in train}
        assert {"SIM0001", "SIM0002"} <= {r.keyer_id for r in train}
        assert len(train) + len(test) == len(RECORDS)


def test_leave_one_keyer_out_on_simulated_only() -> None:
    sims = [record("SIM0001"), record("SIM0002")]
    assert [k for k, _, _ in splits.leave_one_keyer_out(sims)] == ["SIM0001", "SIM0002"]


def test_train_val_split_is_by_keyer_and_reproducible() -> None:
    records = [record(f"SIM{i:04d}") for i in range(1, 41)] + [record("SIM0001", "S02")]
    train, val = splits.train_val_split(records, 0.1, seed=3)
    assert len({r.keyer_id for r in val}) == 4
    assert not ({r.keyer_id for r in train} & {r.keyer_id for r in val})
    assert len(train) + len(val) == len(records)
    assert [r.base for r in splits.train_val_split(records, 0.1, seed=3)[1]] == [r.base for r in val]


def test_enrol_test_halves_cut_at_the_word_gap_nearest_the_middle() -> None:
    labels = simulate_keying("CQ CQ DE K03 TUNIS INSAT", FistParams(wpm=20), np.random.default_rng(0))
    enrol, test = splits.enrol_test_halves(labels)
    validate_labels(enrol)
    validate_labels(test)
    assert f"{labels_text(enrol)} {labels_text(test)}" == labels_text(labels)
    middle = (labels.t_start_ms.iloc[0] + labels.t_end_ms.iloc[-1]) / 2
    gaps = labels[labels.element == "gap_word"]
    centres = (gaps.t_start_ms + gaps.t_end_ms) / 2
    nearest = gaps.iloc[int(np.argmin(np.abs(centres - middle)))]
    assert enrol.t_end_ms.iloc[-1] == nearest.t_start_ms and test.t_start_ms.iloc[0] == nearest.t_end_ms
    assert len(enrol) + len(test) + 1 == len(labels)


def test_enrol_test_halves_without_word_gaps_cut_between_letters() -> None:
    labels = simulate_keying("PARIS", FistParams(wpm=20), np.random.default_rng(0))
    enrol, test = splits.enrol_test_halves(labels)
    assert labels_text(enrol) + labels_text(test) == "PARIS"


def test_unknown_operator_rounds() -> None:
    rounds = list(splits.unknown_operator_rounds(["K02", "K01", "K03", "K01"]))
    assert rounds == [("K01", ["K02", "K03"]), ("K02", ["K01", "K03"]), ("K03", ["K01", "K02"])]
    with pytest.raises(ValueError):
        list(splits.unknown_operator_rounds(["K01"]))
