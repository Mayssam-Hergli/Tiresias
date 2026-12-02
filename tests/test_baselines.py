"""Tests for the duration decoders B0 / B1, their shared letter assembly, and the decoder registry.

Measured on 60 random simulated sessions (seed 51): B1 median CER 4.6 % on exact label durations,
11 % mean through the DSP front end at >= 0 dB without impairments; B0 (fixed 20 WPM) is > 100 %
on random speeds, as expected of a fixed-threshold baseline.
"""
from __future__ import annotations

import numpy as np
import pytest

from common.formats import labels_text
from common.morse import MARKS
from decoders import b0_threshold as b0
from decoders import b1_adaptive as b1
from decoders.base import check_contract, get_decoder
from decoders.timing import LetterAssembler, best_kmeans_1d
from dsp.frontend import run_frontend
from eval.metrics import cer
from sim.fist import FistParams, simulate_keying
from sim.generate import ChannelParams, simulate_session
from sim.text import random_text

TEXT = "CQ CQ DE K03 QTH TUNIS NAME ASSLEMA RST 599 HW? = TIRESIAS INSAT 73 SK"


def durations_for(text: str, fist: FistParams, seed: int = 0) -> list[tuple[bool, float]]:
    """Key-down/up durations as the front end would give them: leading and trailing silence."""
    labels = simulate_keying(text, fist, np.random.default_rng(seed), start_ms=500.0)
    runs = [(e in MARKS, end - start) for e, start, end in labels.itertuples(index=False)]
    return [(False, 500.0)] + runs + [(False, 3000.0)]


def decode_all(module, durations, **config) -> str:
    text, _ = module.decode(durations, module.init_state(**config))
    return text.strip()


# ---------------------------------------------------------------- registry

@pytest.mark.parametrize("name", ["b0", "b1"])
def test_registry_returns_modules_that_follow_the_contract(name: str) -> None:
    module = get_decoder(name)
    assert module.INPUT_KIND == "durations"
    check_contract(module)


def test_registry_rejects_unknown_names_and_broken_modules() -> None:
    with pytest.raises(KeyError, match="unknown decoder"):
        get_decoder("b9")
    import types
    with pytest.raises(TypeError, match="INPUT_KIND"):
        check_contract(types.ModuleType("broken"))


# ---------------------------------------------------------------- letter assembly

def test_letter_assembler() -> None:
    a = LetterAssembler()
    out = "".join(a.push(e) for e in ["gap_word", "dash", "gap_symbol", "dot", "gap_letter", "dot",
                                      "gap_word", "gap_word", "dot", "gap_symbol", "dot"])
    assert out == "NE "                        # no leading space, no double space
    assert a.flush() == "I"
    junk = LetterAssembler()
    assert "".join(junk.push(e) for e in ["dot"] * 8 + ["gap_letter", "dash", "gap_word"]) == "T "


def test_best_kmeans_avoids_an_empty_cluster() -> None:
    # letter gaps stretched to ~5.8 units sit next to the nominal word-gap start
    logs = np.log(np.array([1.0] * 20 + [5.8] * 10 + [16.0] * 4))
    centres = best_kmeans_1d(logs, [np.log([1.0, 3.0, 7.0]), np.quantile(logs, [0.2, 0.65, 0.95])])
    np.testing.assert_allclose(np.exp(centres), [1.0, 5.8, 16.0], rtol=1e-6)


# ---------------------------------------------------------------- B0

def test_b0_is_exact_at_its_assumed_speed_and_lost_elsewhere() -> None:
    fist = FistParams(wpm=20)
    assert decode_all(b0, durations_for(TEXT, fist), wpm=20) == TEXT
    assert cer(TEXT, decode_all(b0, durations_for(TEXT, FistParams(wpm=8)), wpm=20)) > 0.5


# ---------------------------------------------------------------- B1

@pytest.mark.parametrize("wpm", [6.0, 15.0, 25.0, 38.0])
def test_b1_follows_any_speed(wpm: float) -> None:
    fist = FistParams(wpm=wpm, jitter=0.08, dash_dot_ratio=3.2, gap_stretch_letter=1.3, gap_stretch_word=1.6)
    assert cer(TEXT, decode_all(b1, durations_for(TEXT, fist))) <= 0.03


def test_b1_handles_strongly_stretched_letter_gaps() -> None:
    fist = FistParams(wpm=37, jitter=0.1, gap_stretch_letter=1.93, gap_stretch_word=2.32)
    assert cer(TEXT, decode_all(b1, durations_for(TEXT, fist))) <= 0.03


def test_b1_tracks_a_speed_change() -> None:
    """A 1.5x jump is absorbed; a sudden 2x jump costs ~5 letters while the 50-element window
    refills (window 20 adapts faster but is worse on normal sessions: 6.2 % vs 4.6 % median CER)."""
    text_a, text_b = "CQ CQ DE K03 QTH TUNIS NAME ASSLEMA", "RST 599 HW = TIRESIAS INSAT 73 TU"
    slow = durations_for(text_a, FistParams(wpm=15, jitter=0.05))
    fast = durations_for(text_b, FistParams(wpm=22, jitter=0.05), seed=1)
    text, state = b1.decode(slow + fast, None)
    assert cer(f"{text_a} {text_b}", text) <= 0.05
    assert state.wpm == pytest.approx(22, rel=0.1)


def test_b1_gives_the_same_text_whatever_the_chunking() -> None:
    durations = durations_for(TEXT, FistParams(wpm=22, jitter=0.15))
    whole = decode_all(b1, durations)
    state, pieces = b1.init_state(), ""
    for i in range(0, len(durations), 7):
        out, state = b1.decode(durations[i:i + 7], state)
        pieces += out
    assert pieces.strip() == whole


def test_b1_rejects_unknown_method() -> None:
    with pytest.raises(ValueError):
        b1.init_state(method="gmm")


def test_b1_decodes_audio_through_the_front_end() -> None:
    for index in range(3):
        rng = np.random.default_rng(index)
        fist = FistParams(wpm=float(rng.uniform(10, 30)), jitter=0.1)
        s = simulate_session(index, seed=52, fist=fist, channel=ChannelParams(tone_hz=750.0, snr_db=10.0))
        hypothesis, _ = b1.decode(run_frontend(s.audio, with_spectrogram=False).durations, None)
        assert cer(labels_text(s.labels), hypothesis) <= 0.05, index


def test_random_text_still_decodes_with_b1() -> None:
    rng = np.random.default_rng(9)
    text = random_text(rng, target_units=1200)
    assert cer(text, decode_all(b1, durations_for(text, FistParams(wpm=20, jitter=0.1)))) <= 0.03
