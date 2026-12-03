"""Tests for decoder M2 (spectrogram -> causal CNN + GRU -> CTC, streaming).

The quality tests need the trained checkpoints/m2.pt (gitignored; train it with
python -m decoders.m2_cnn_gru_ctc.train) and are skipped without it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from common.formats import labels_text
from decoders import b1_adaptive as b1
from decoders.base import get_decoder
from decoders.m2_cnn_gru_ctc import infer, model, train
from dsp.frontend import run_frontend
from eval.metrics import cer
from sim.fist import FistParams
from sim.generate import ChannelParams, generate_dataset, simulate_session

CHECKPOINT = Path("checkpoints/m2.pt")
needs_checkpoint = pytest.mark.skipif(not CHECKPOINT.exists(), reason="checkpoints/m2.pt not trained here")


def small_model(seed: int = 0) -> model.CNNGRUCTC:
    torch.manual_seed(seed)
    net = model.CNNGRUCTC(hidden=32).eval()
    for module in net.modules():  # non-trivial BatchNorm statistics
        if isinstance(module, torch.nn.BatchNorm2d):
            module.running_mean.uniform_(-0.5, 0.5)
            module.running_var.uniform_(0.5, 2.0)
    return net


def test_default_model_stays_under_one_million_parameters() -> None:
    assert model.count_parameters(model.CNNGRUCTC()) < model.MAX_PARAMS


def test_normalization_is_gain_invariant() -> None:
    spec = np.random.default_rng(0).normal(-60, 10, (50, 26))
    np.testing.assert_allclose(model.normalize(spec), model.normalize(spec + 30.0), atol=1e-6)
    assert model.normalize(np.zeros((0, 26))).shape == (0, 26)


def test_model_is_causal() -> None:
    net = small_model()
    x = torch.randn(1, 80, 26)
    y = x.clone()
    y[:, 50:] = torch.randn(1, 30, 26)                     # change only the future
    out_x, _ = net(x)
    out_y, _ = net(y)
    assert torch.allclose(out_x[:50], out_y[:50], atol=1e-5)
    assert not torch.allclose(out_x[50:], out_y[50:], atol=1e-3)


def test_streaming_equals_whole_sequence() -> None:
    net = small_model()
    x = torch.randn(1, 137, 26)
    whole, _ = net(x)
    context, hidden, parts = None, None, []
    for a, b in [(0, 1), (1, 10), (10, 11), (11, 60), (60, 137)]:
        out, context, hidden = net.stream(x[:, a:b], context, hidden)
        parts.append(out)
    assert torch.allclose(torch.cat(parts), whole, atol=1e-5)


def test_decode_gives_the_same_text_for_any_chunking(tmp_path: Path) -> None:
    path = tmp_path / "m2.pt"
    net = small_model(1)
    torch.save({"config": {"hidden": 32}, "state_dict": net.state_dict()}, path)
    audio = simulate_session(0, seed=81, channel=ChannelParams(snr_db=5.0)).audio[:24000]
    whole, _ = infer.decode(audio, infer.init_state(path))
    state, pieces, i = infer.init_state(path), "", 0
    for n in [1, 159, 40, 333, 1000, 7, 22460]:
        text, state = infer.decode(audio[i:i + n], state)
        pieces += text
        i += n
    assert pieces == whole


def test_spectrogram_matches_the_contract_band() -> None:
    audio = np.random.default_rng(0).normal(0, 0.1, 8000).astype(np.float32)
    spec = infer.compute_spectrogram(audio)
    assert spec.shape == (1 + (8000 - 160) // 40, 26)


def test_tiny_training_run_saves_a_loadable_checkpoint(tmp_path: Path) -> None:
    generate_dataset(4, tmp_path / "sim", seed=3, noise_dir=None, date="2026-12-03", echo=lambda _: None)
    checkpoint = train.train(tmp_path / "sim", tmp_path / "m2.pt", steps=2, batch_size=2, hidden=16,
                             eval_every=2, workers=0, device="cpu", echo=lambda _: None)
    assert checkpoint["n_params"] < model.MAX_PARAMS and (tmp_path / "m2.pt").exists()
    text, _ = infer.decode(np.zeros(8000, np.float32), infer.init_state(tmp_path / "m2.pt"))
    assert isinstance(text, str)


def test_missing_checkpoint_explains_how_to_train(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="decoders.m2_cnn_gru_ctc.train"):
        infer.init_state(tmp_path / "nope.pt")


# ---------------------------------------------------------------- quality (trained checkpoint)

@needs_checkpoint
def test_m2_decodes_clean_audio_through_the_registry() -> None:
    decoder = get_decoder("m2")
    errors = []
    for index in range(6):
        s = simulate_session(index, seed=82, fist=FistParams(wpm=8 + 5 * index, jitter=0.1),
                             channel=ChannelParams(tone_hz=600 + 60 * index, snr_db=10.0))
        errors.append(cer(labels_text(s.labels), decoder.decode(s.audio, decoder.init_state())[0]))
    assert np.mean(errors) <= 0.08


@needs_checkpoint
def test_m2_beats_b1_at_low_snr() -> None:
    m2_err, b1_err = [], []
    for index in range(8):
        s = simulate_session(index, seed=83, fist=FistParams(wpm=18, jitter=0.1),
                             channel=ChannelParams(tone_hz=700.0, snr_db=-10.0))
        ref = labels_text(s.labels)
        m2_err.append(cer(ref, infer.decode(s.audio, infer.init_state(CHECKPOINT))[0]))
        b1_err.append(cer(ref, b1.decode(run_frontend(s.audio, with_spectrogram=False).durations, None)[0]))
    assert np.mean(m2_err) < np.mean(b1_err)
