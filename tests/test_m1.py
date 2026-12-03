"""Tests for decoder M1 (durations -> BiGRU / Transformer -> CTC).

The quality tests need the trained checkpoints/m1.pt (gitignored; train it with
python -m decoders.m1_bigru_ctc.train) and are skipped without it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from common.formats import labels_text
from common.morse import CTC_VOCAB, MARKS
from decoders import b1_adaptive as b1
from decoders.base import get_decoder
from decoders.m1_bigru_ctc import infer, model, train
from dsp.frontend import run_frontend
from eval.metrics import cer
from sim.generate import simulate_session

CHECKPOINT = Path("checkpoints/m1.pt")
needs_checkpoint = pytest.mark.skipif(not CHECKPOINT.exists(), reason="checkpoints/m1.pt not trained here")


def label_runs(s) -> list[tuple[bool, float]]:
    runs = [(e in MARKS, end - start) for e, start, end in s.labels.itertuples(index=False)]
    return [(False, s.labels.t_start_ms.iloc[0])] + runs + [(False, 2000.0)]


# ---------------------------------------------------------------- model pieces

def test_features_are_speed_invariant_in_the_relative_column() -> None:
    runs = [(False, 500.0), (True, 60.0), (False, 60.0), (True, 180.0), (False, 420.0)]
    slow = model.features([(on, 2 * d) for on, d in runs])
    fast = model.features(runs)
    assert fast.shape == (5, 3) and fast.dtype == np.float32
    np.testing.assert_allclose(slow[:, 2], fast[:, 2], atol=1e-6)               # duration / median mark
    np.testing.assert_allclose(slow[:, 1] - fast[:, 1], np.log(2), atol=1e-6)    # log duration
    assert model.features([]).shape == (0, 3)


@pytest.mark.parametrize("kind", ["bigru", "transformer"])
def test_models_give_ctc_log_probs_and_ignore_padding(kind: str) -> None:
    torch.manual_seed(0)
    net = model.build_model(kind, **({"hidden": 16} if kind == "bigru" else {"d_model": 16, "n_layers": 1})).eval()
    x = torch.randn(2, 30, 3)
    lengths = torch.tensor([30, 12])
    out = net(x, lengths)
    assert out.shape == (30, 2, len(CTC_VOCAB))
    assert torch.allclose(out.exp().sum(-1), torch.ones(30, 2), atol=1e-5)
    x2 = x.clone()
    x2[1, 12:] = 99.0                                                            # change only the padding
    assert torch.allclose(net(x2, lengths)[:12, 1], out[:12, 1], atol=1e-5)
    with pytest.raises(ValueError):
        model.build_model("lstm")


def test_greedy_ctc_collapses_repeats_and_drops_blanks() -> None:
    ids = [0, 2, 2, 0, 2, 1, 1, 0, 3]                                            # blank A A blank A space space blank B
    log_probs = torch.full((len(ids), len(CTC_VOCAB)), -10.0)
    log_probs[torch.arange(len(ids)), torch.tensor(ids)] = 0.0
    assert infer.greedy_ctc_decode(log_probs) == "AA B"
    assert infer.greedy_path(log_probs) == [("A", 1), ("A", 4), (" ", 5), ("B", 8)]


def test_augmentation_keeps_a_valid_alternating_sequence() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        f, target, text = train.sample_sequence(rng, augmented=True)
        on = f[:, 0]
        assert np.all(on[1:] != on[:-1]) and on[0] == 0 and on[-1] == 0
        assert len(f) >= len(target) and target                                  # CTC needs T >= L


def test_tiny_training_run_saves_a_loadable_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "m1.pt"
    checkpoint = train.train(path, steps=3, batch_size=4, hidden=8, eval_every=3, device="cpu", workers=0,
                             echo=lambda _: None)
    assert path.exists() and set(checkpoint["val_cer"]) == {"clean", "augmented"}
    state = infer.init_state(path)
    text, state = infer.decode([(False, 300.0), (True, 60.0), (False, 2000.0)], state)
    assert isinstance(text, str)


def test_missing_checkpoint_explains_how_to_train(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="decoders.m1_bigru_ctc.train"):
        infer.init_state(tmp_path / "nope.pt")


# ---------------------------------------------------------------- quality (trained checkpoint)

@needs_checkpoint
def test_m1_beats_b1_on_simulated_durations() -> None:
    m1_cer, b1_cer = [], []
    for index in range(30):
        s = simulate_session(index, seed=71)
        ref, runs = labels_text(s.labels), label_runs(s)
        m1_cer.append(cer(ref, infer.decode(runs, infer.init_state(CHECKPOINT))[0]))
        b1_cer.append(cer(ref, b1.decode(runs, None)[0]))
    assert np.mean(m1_cer) < np.mean(b1_cer)
    assert np.median(m1_cer) <= 0.03


@needs_checkpoint
def test_m1_through_the_front_end_and_registry() -> None:
    decoder = get_decoder("m1")
    errors = []
    for index in range(12):
        s = simulate_session(index, seed=72)
        if s.meta["channel"]["snr_db"] is not None and s.meta["channel"]["snr_db"] < 0:
            continue
        if set(s.meta["channel"]["impairments"]) - {"noise"}:
            continue
        durations = run_frontend(s.audio, with_spectrogram=False).durations
        errors.append(cer(labels_text(s.labels), decoder.decode(durations, decoder.init_state())[0]))
    assert errors and np.mean(errors) <= 0.08


@needs_checkpoint
def test_streaming_m1_matches_offline() -> None:
    s = simulate_session(3, seed=73)
    runs = label_runs(s)
    offline, _ = infer.decode(runs, infer.init_state(CHECKPOINT))
    state, streamed = infer.init_state(CHECKPOINT), ""
    for i in range(0, len(runs), 5):
        text, state = infer.decode(runs[i:i + 5], state)
        streamed += text
    assert cer(offline, streamed) <= 0.05
    assert cer(labels_text(s.labels), streamed) <= 0.1
