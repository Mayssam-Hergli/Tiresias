"""Tests for common/morse.py: table, PARIS timing, round trips, CTC vocabulary."""
from __future__ import annotations

import pytest

from common import morse


def test_dot_is_60_ms_at_20_wpm() -> None:
    assert morse.unit_ms(20) == pytest.approx(60.0)


def test_paris_with_word_gap_spans_exactly_50_units() -> None:
    elements = morse.text_to_elements("PARIS ")
    assert morse.total_units(elements) == 50
    assert elements[-1] == "gap_word"


def test_paris_nominal_timing_at_20_wpm() -> None:
    rows = morse.nominal_timing("PARIS ", wpm=20)
    assert rows[0][2] - rows[0][1] == pytest.approx(60.0)        # first element: P's dot
    assert rows[-1][2] - rows[0][1] == pytest.approx(50 * 60.0)  # 3000 ms
    for (_, _, end), (_, start, _) in zip(rows, rows[1:]):       # contiguous
        assert start == end


@pytest.mark.parametrize("text", [
    "PARIS", "CQ CQ DE K03", "ASSLEMA INSAT TUNIS TIRESIAS", "RST 599 73", "QTH? TUNIS/INSAT = OK.",
    "1234567890", "A, B. C? D/E=F",
])
def test_text_elements_text_round_trip(text: str) -> None:
    assert morse.elements_to_text(morse.text_to_elements(text)) == text


def test_every_vocab_character_round_trips() -> None:
    chars = [c for c in morse.CTC_VOCAB if c not in (morse.BLANK, " ")]
    text = " ".join(chars)
    assert morse.elements_to_text(morse.text_to_elements(text)) == text


def test_table_covers_exactly_the_vocabulary() -> None:
    assert set(morse.MORSE_TABLE) == set(morse.CTC_VOCAB) - {morse.BLANK, " "}
    assert len(set(morse.MORSE_TABLE.values())) == len(morse.MORSE_TABLE)  # codes are unique


def test_ctc_vocabulary_order_is_fixed() -> None:
    vocab = morse.CTC_VOCAB
    assert len(vocab) == 43
    assert vocab[0] == morse.BLANK and morse.BLANK_INDEX == 0
    assert vocab[1] == " "
    assert vocab[2] == "A" and vocab[27] == "Z"
    assert vocab[28] == "0" and vocab[37] == "9"
    assert vocab[38:] == [".", ",", "?", "/", "="]


def test_decoders_base_re_exports_the_same_vocabulary() -> None:
    from decoders import base
    assert base.CTC_VOCAB is morse.CTC_VOCAB


def test_indices_round_trip() -> None:
    indices = morse.text_to_indices("cq de  k03")
    assert morse.BLANK_INDEX not in indices
    assert morse.indices_to_text([0] + indices + [0]) == "CQ DE K03"


def test_normalize_text() -> None:
    assert morse.normalize_text("  cq\tde \n k03 ") == "CQ DE K03"
    with pytest.raises(ValueError, match="'@'"):
        morse.normalize_text("A@B")


def test_char_elements() -> None:
    assert morse.char_to_elements("a") == ["dot", "gap_symbol", "dash"]
    assert morse.text_to_elements("EE") == ["dot", "gap_letter", "dot"]
    assert morse.text_to_elements("E E") == ["dot", "gap_word", "dot"]


def test_unknown_pattern_raises_or_is_replaced() -> None:
    bad = ["dot"] * 7  # 7 dots is not a character
    with pytest.raises(ValueError, match="not a Morse character"):
        morse.elements_to_text(bad)
    assert morse.elements_to_text(bad + ["gap_letter", "dot"], unknown="?") == "?E"


def test_leading_and_trailing_gaps_are_ignored_when_decoding() -> None:
    assert morse.elements_to_text(["gap_word", "dot", "gap_word"]) == "E"


def test_invalid_speed_and_element() -> None:
    with pytest.raises(ValueError):
        morse.unit_ms(0)
    with pytest.raises(ValueError, match="unknown element"):
        morse.elements_to_text(["dit"])
