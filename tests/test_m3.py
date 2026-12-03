"""Tests for the bonus decoder M3: character LM, CTC prefix beam search, streaming M2 + LM.

Measured (6 sessions each, 15-25 WPM, M2 checkpoint after 8000 steps): CER at -10 dB 46.1 % (M2
greedy) -> 38.5 % (M3, alpha 0.6, beta 1.5); at -5 dB 7.9 % -> 6.4 %. The LM is trained on the same
generator as the simulated texts, so on simulated data this gain is an upper bound.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

from common.formats import labels_text
from common.morse import CHAR_TO_INDEX, CTC_VOCAB
from decoders.m2_cnn_gru_ctc import infer as m2
from decoders.m3_lm import beam_search, infer as m3
from decoders.m3_lm.lm import ALPHABET, CharLM, build_default_lm
from eval.metrics import cer
from sim.fist import FistParams
from sim.generate import ChannelParams, simulate_session

needs_checkpoint = pytest.mark.skipif(not m2.DEFAULT_CHECKPOINT.exists(), reason="checkpoints/m2.pt not trained here")


@pytest.fixture(scope="module")
def lm() -> CharLM:
    return build_default_lm(n_texts=500)


def frames_for(chars: list[str | dict[str, float]], blank_between: bool = True) -> np.ndarray:
    """Log-prob frames: a char (prob 1) or a {char: prob} mix per frame, blanks between."""
    rows = []
    for item in chars:
        row = np.full(len(CTC_VOCAB), 1e-6)
        for char, p in ({item: 1.0} if isinstance(item, str) else item).items():
            row[CHAR_TO_INDEX[char]] = p
        rows.append(row / row.sum())
        if blank_between:
            blank = np.full(len(CTC_VOCAB), 1e-6)
            blank[0] = 1.0
            rows.append(blank / blank.sum())
    return np.log(np.array(rows))


def test_lm_is_a_normalized_distribution(lm: CharLM) -> None:
    for context in ["", "CQ", "TIRES", "ZZZQX", "73 "]:
        total = sum(np.exp(lm.log_prob(context, c)) for c in ALPHABET)
        assert total == pytest.approx(1.0, abs=1e-9)
    assert lm.log_prob("TIRESIA", "S") > lm.log_prob("TIRESIA", "E")
    assert pickle.loads(pickle.dumps(lm)).log_prob("TIRESIA", "S") == lm.log_prob("TIRESIA", "S")


def test_beam_search_without_lm_matches_greedy_on_clear_frames() -> None:
    text, _ = beam_search.ctc_prefix_beam_search(frames_for(list("CQ DE K03")), lm=None, beam=8)
    assert text == "CQ DE K03"


def test_lm_resolves_an_ambiguous_character(lm: CharLM) -> None:
    frames = frames_for(list("TIRESIA") + [{"E": 0.55, "S": 0.45}])
    assert beam_search.ctc_prefix_beam_search(frames, lm=None)[0] == "TIRESIAE"
    assert beam_search.ctc_prefix_beam_search(frames, lm=lm, alpha=1.0)[0] == "TIRESIAS"


def test_incremental_search_commits_the_agreed_prefix(lm: CharLM) -> None:
    frames = frames_for(list("CQ CQ DE TUNIS"))
    whole = beam_search.PrefixBeamSearch(lm)
    whole.step(frames)
    pieces = beam_search.PrefixBeamSearch(lm)
    out = ""
    for i in range(0, len(frames), 3):
        pieces.step(frames[i:i + 3])
        out += pieces.commit()
    assert pieces.best() == whole.best() == "CQ CQ DE TUNIS"
    assert out and "CQ CQ DE TUNIS".startswith(out)
    assert all(len(s) <= 3 for s in pieces.beams)          # committed text left the beams


@needs_checkpoint
def test_m3_registry_and_chunking(lm: CharLM) -> None:
    from decoders.base import get_decoder
    assert get_decoder("m3").INPUT_KIND == "audio"
    s = simulate_session(0, seed=98, fist=FistParams(wpm=18, jitter=0.1), channel=ChannelParams(tone_hz=700.0, snr_db=10.0))
    whole, _ = m3.decode(s.audio, m3.init_state(lm=lm))
    state, pieces = m3.init_state(lm=lm), ""
    for i in range(0, len(s.audio), 1600):
        text, state = m3.decode(s.audio[i:i + 1600], state)
        pieces += text
    assert cer(labels_text(s.labels), whole) <= 0.1
    assert cer(whole.strip(), pieces.strip()) <= 0.05


@needs_checkpoint
def test_m3_helps_m2_at_low_snr(lm: CharLM) -> None:
    model = m2.load_model(m2.DEFAULT_CHECKPOINT)
    greedy, fused = [], []
    for i in range(6):
        s = simulate_session(i, seed=97, fist=FistParams(wpm=float(np.random.default_rng(i).uniform(15, 25)), jitter=0.1),
                             channel=ChannelParams(tone_hz=700.0, snr_db=-10.0))
        ref = labels_text(s.labels)
        greedy.append(cer(ref, m2.decode(s.audio, m2.M2State(model=model))[0]))
        fused.append(cer(ref, m3.decode(s.audio, m3.init_state(lm=build_default_lm(), model=model))[0]))
    assert np.mean(fused) < np.mean(greedy)
