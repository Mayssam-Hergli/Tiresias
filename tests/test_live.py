"""Tests for live/stream.py: the live pipeline on simulated audio (no microphone)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from common.formats import labels_text, write_wav
from eval.metrics import cer
from live import stream
from sim.fist import FistParams
from sim.generate import ChannelParams, simulate_session


def session(index: int = 0, wpm: float = 18.0, snr_db: float = 10.0):
    return simulate_session(index, seed=61, fist=FistParams(wpm=wpm, jitter=0.1),
                            channel=ChannelParams(tone_hz=700.0, snr_db=snr_db))


def test_pipeline_decodes_streamed_audio_with_b1() -> None:
    for index, wpm in enumerate((12.0, 25.0)):
        s = session(index, wpm)
        assert cer(labels_text(s.labels), stream.decode_audio(s.audio, "b1")) <= 0.05


def test_pipeline_reports_new_text_and_state_per_step() -> None:
    s = session(2)
    pipeline = stream.LivePipeline("b1")
    pieces, columns = [], 0
    for i in range(0, len(s.audio), 4000):            # 0.5 s chunks, as queued by the callback
        pipeline.feed(s.audio[i:i + 4000])
        state = pipeline.step()
        pieces.append(state.text)
        columns += state.spectrogram_col.shape[1]
        assert state.spectrogram_col.shape[0] == 129
    assert "".join(pieces) == pipeline.text
    assert columns == 1 + (len(s.audio) - 160) // 40
    assert state.extra["tone_hz"] == pytest.approx(700.0, abs=10.0) and state.extra["wpm"] > 0
    empty = pipeline.step()
    assert empty.text == "" and empty.spectrogram_col.shape == (129, 0)


def test_operator_identification_is_called_with_recent_durations() -> None:
    calls = []

    def identify(durations):
        calls.append(durations)
        return "K03", 0.9

    s = session(3)
    pipeline = stream.LivePipeline("b1", identify=identify)
    for i in range(0, len(s.audio), 8000):
        pipeline.process(s.audio[i:i + 8000])
    assert calls and all(len(c) <= stream.IDENTIFY_DURATIONS for c in calls)
    assert pipeline.operator == "K03" and pipeline.confidence == 0.9


def test_file_playback_runs_at_real_speed(tmp_path: Path) -> None:
    s = session(4, wpm=25)
    write_wav(tmp_path / "x.wav", s.audio)
    pipeline = stream.LivePipeline("b1")
    started = time.perf_counter()
    pipeline.play_file(tmp_path / "x.wav", speed=10.0)
    while pipeline.playing:
        pipeline.step()
        time.sleep(0.02)
    pipeline.step()
    pipeline.stop()
    assert time.perf_counter() - started >= 0.9 * len(s.audio) / 8000 / 10
    pipeline.process(np.zeros(24000, dtype=np.float32))
    assert cer(labels_text(s.labels), pipeline.text) <= 0.05


def test_cli_decodes_a_wav(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch) -> None:
    s = session(5, wpm=30)
    write_wav(tmp_path / "x.wav", s.audio)
    real_play = stream.LivePipeline.play_file
    monkeypatch.setattr(stream.LivePipeline, "play_file", lambda self, path: real_play(self, path, speed=20.0))
    assert stream.main(["--decoder", "b1", "--wav", str(tmp_path / "x.wav")]) == 0
    out = capsys.readouterr().out
    assert cer(labels_text(s.labels), out.split("\n", 1)[1]) <= 0.05
