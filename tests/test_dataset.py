"""Tests for alignment/dataset.py: session listing, segmentation, features, CTC batches."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from alignment import dataset as ds
from common import formats
from common.morse import CTC_VOCAB, MARKS, indices_to_text
from sim.fist import ClockParams, FistParams, labels_to_key_log, simulate_keying
from sim.generate import ChannelParams, generate_dataset, render_audio
from sim.text import random_text

FS = 8000


def write_long_session(root: Path, seconds: float = 90.0, base: str = "K05_S01_quiet") -> pd.DataFrame:
    """A ~90 s recorded-like session (25 WPM, 10 dB SNR, 700 Hz) with aligned labels; returns labels."""
    rng = np.random.default_rng(0)
    fist = FistParams(wpm=25, jitter=0.1)
    text = random_text(rng, target_units=seconds * 1000 / 48.0)
    labels = simulate_keying(text, fist, rng, start_ms=800.0)
    n = int((labels.t_end_ms.iloc[-1] + 1500) / 1000 * FS)
    audio, _, _ = render_audio(labels, n, ChannelParams(tone_hz=700.0, snr_db=10.0), rng, [])
    key_log = labels_to_key_log(labels, n / FS, ClockParams(), rng)
    meta = {"keyer_id": "K05", "session_id": "S01", "condition": "quiet", "text_keyed": text,
            "mic": "laptop-internal", "distance_cm": 50, "date": "2026-12-02", "duration_s": n / FS}
    paths = formats.SessionPaths(root, base)
    paths.wav.parent.mkdir(parents=True, exist_ok=True)
    paths.labels.parent.mkdir(parents=True, exist_ok=True)
    formats.write_wav(paths.wav, audio)
    formats.write_key_log(paths.key_log, key_log)
    formats.write_meta(paths.meta, meta)
    formats.write_labels(paths.labels, labels)
    formats.write_meta(paths.aligned_meta, meta | {"alignment": {"method": "xcorr"}})
    return labels


@pytest.fixture(scope="module")
def long_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("long")
    write_long_session(root)
    return root


@pytest.fixture(scope="module")
def sim_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("sim")
    generate_dataset(6, root, seed=3, noise_dir=None, date="2026-12-02", echo=lambda _: None)
    return root


# ---------------------------------------------------------------- listing

def test_list_sessions(sim_root: Path) -> None:
    records = ds.list_sessions(sim_root)
    assert [r.base for r in records] == [f"SIM{i:04d}_S01_sim" for i in range(1, 7)]
    assert all(r.labels_path is not None and r.meta["alignment"]["method"] == "exact" for r in records)
    assert records[0].text_keyed == formats.read_meta(records[0].wav_path.with_suffix(".json"))["text_keyed"]


def test_unlabelled_sessions_are_skipped_unless_asked(tmp_path: Path) -> None:
    write_long_session(tmp_path)
    formats.SessionPaths(tmp_path, "K05_S01_quiet").labels.unlink()
    assert ds.list_sessions(tmp_path) == []
    [record] = ds.list_sessions(tmp_path, labelled_only=False)
    assert record.labels_path is None and "alignment" not in record.meta
    with pytest.raises(ValueError, match="run python -m alignment.align"):
        ds.load_labels(record)


# ---------------------------------------------------------------- segments

def test_long_session_is_cut_into_whole_words_at_word_gaps(long_root: Path) -> None:
    [record] = ds.list_sessions(long_root)
    labels = ds.load_labels(record)
    duration_ms = record.meta["duration_s"] * 1000
    segments = ds.make_segments(record, labels, duration_ms, max_s=20.0)
    assert len(segments) >= 4
    assert " ".join(s.text for s in segments) == formats.labels_text(labels)  # nothing lost or doubled
    for prev, seg in zip(segments, segments[1:]):
        assert prev.end_ms <= seg.start_ms                                   # no overlap
        assert labels.element.iloc[seg.first_row - 1] == "gap_word"          # cut at a word gap
    for seg in segments:
        rows = labels.iloc[seg.first_row:seg.last_row + 1]
        assert rows.element.iloc[0] in MARKS and rows.element.iloc[-1] in MARKS
        assert rows.t_end_ms.iloc[-1] - rows.t_start_ms.iloc[0] <= 20_000.0
        assert 0 <= seg.start_ms < rows.t_start_ms.iloc[0] and rows.t_end_ms.iloc[-1] < seg.end_ms <= duration_ms
        assert rows.t_start_ms.iloc[0] - seg.start_ms <= 1000.0 + 1e-9      # at most 1 s of padding


def test_a_word_longer_than_the_limit_is_its_own_segment(long_root: Path) -> None:
    [record] = ds.list_sessions(long_root)
    labels = ds.load_labels(record)
    segments = ds.make_segments(record, labels, record.meta["duration_s"] * 1000, max_s=0.5)
    assert " ".join(s.text for s in segments) == formats.labels_text(labels)
    assert all(" " not in s.text for s in segments)                           # one word each


def test_unknown_letters_are_left_out_of_the_target() -> None:
    elements = ["dot", "gap_symbol"] * 7 + ["dot", "gap_word", "dash"]      # 8 dots (error), then T
    assert ds.segment_text(elements) == ("T", 1)


# ---------------------------------------------------------------- items

def test_duration_items_cover_the_segment_and_spell_the_target(long_root: Path) -> None:
    data = ds.MorseDataset(ds.list_sessions(long_root), mode="durations")
    for i in range(len(data)):
        features, target = data[i]
        seg = data.segments[i]
        runs = features.numpy()
        assert runs.shape[1] == 2 and runs[0, 0] == 0.0 and runs[-1, 0] == 0.0
        assert np.all(runs[1:, 0] != runs[:-1, 0])                           # on/off alternate
        assert runs[:, 1].sum() == pytest.approx(seg.end_ms - seg.start_ms, abs=0.01)
        assert indices_to_text(target.tolist()) == seg.text


def test_spectrogram_items_follow_the_contract_framing(long_root: Path) -> None:
    data = ds.MorseDataset(ds.list_sessions(long_root), mode="spectrogram")
    labels = ds.load_labels(data.segments[0].record)
    for i in range(len(data)):
        features, _ = data[i]
        seg = data.segments[i]
        assert features.shape[1] == 26
        # one frame per 5 ms; a segment touching the start or end of the file has up to 2 fewer,
        # since no frame is centred in its first or last 10 ms (centres at 5 i + 10 ms)
        assert features.shape[0] == pytest.approx((seg.end_ms - seg.start_ms) / 5.0, abs=2.5)
    # 700 Hz is bin 22.4 -> index 9 or 10 of the M2 band; it is loud during marks only
    features, _ = data[0]
    seg = data.segments[0]
    centres = ds.frame_range(seg.start_ms, seg.end_ms, 10**9).start * 5.0 + 10.0 + 5.0 * np.arange(len(features))
    down = np.zeros(len(features), dtype=bool)
    for _, start, end in labels[labels.element.isin(MARKS)].itertuples(index=False):
        down |= (centres >= start + 10) & (centres < end - 10)
    up = np.ones(len(features), dtype=bool)
    for _, start, end in labels[labels.element.isin(MARKS)].itertuples(index=False):
        up &= (centres < start - 10) | (centres >= end + 10)
    tone = features[:, 9:11].max(dim=1).values.numpy()
    assert tone[down].mean() > tone[up].mean() + 15.0                         # dB


def test_contract_spectrogram_matches_the_frontend_stft_once_it_exists() -> None:
    from dsp import frontend
    audio = np.random.default_rng(0).normal(0, 0.1, FS).astype(np.float32)
    try:
        reference = np.asarray(frontend.stft(audio))
    except NotImplementedError:
        pytest.skip("dsp.frontend.stft is not implemented yet (Mayssam, feature/dsp-frontend)")
    assert reference.shape[0] == 129
    np.testing.assert_allclose(ds.contract_spectrogram(audio), reference[13:39].T, atol=1e-3)


def test_transform_is_applied(sim_root: Path) -> None:
    data = ds.MorseDataset(ds.list_sessions(sim_root)[:2], mode="durations",
                           transform=lambda f: np.column_stack([f[:, 0], np.log(f[:, 1])]))
    features, _ = data[0]
    assert features[:, 1].max() < 12  # log(ms), not ms


def test_bad_mode_is_rejected(sim_root: Path) -> None:
    with pytest.raises(ValueError, match="mode"):
        ds.MorseDataset(ds.list_sessions(sim_root), mode="waveform")


# ---------------------------------------------------------------- batches

@pytest.mark.parametrize("mode, n_features", [("durations", 2), ("spectrogram", 26)])
def test_batches_feed_ctc_loss(sim_root: Path, mode: str, n_features: int) -> None:
    data = ds.MorseDataset(ds.list_sessions(sim_root), mode=mode)
    assert len(data) >= 6
    loader = torch.utils.data.DataLoader(data, batch_size=4, collate_fn=ds.collate_ctc)
    inputs, targets, input_lengths, target_lengths = next(iter(loader))
    assert inputs.shape == (4, int(input_lengths.max()), n_features)
    assert targets.ndim == 1 and len(targets) == int(target_lengths.sum())
    assert targets.min() >= 1 and targets.max() < len(CTC_VOCAB)             # no blank in targets
    # stand-in model output, long enough for every target (CTC needs T >= 2 L in the worst case)
    t_out = max(int(input_lengths.max()), 2 * int(target_lengths.max()))
    log_probs = torch.randn(t_out, 4, len(CTC_VOCAB)).log_softmax(2)
    lengths = torch.full((4,), log_probs.shape[0], dtype=torch.long)
    loss = torch.nn.CTCLoss(blank=0)(log_probs, targets, lengths, target_lengths)
    assert torch.isfinite(loss)
