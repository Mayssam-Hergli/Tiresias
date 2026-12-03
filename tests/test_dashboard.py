"""Tests for live/dashboard.py (headless, matplotlib Agg)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from common.formats import labels_text, write_wav  # noqa: E402
from eval.metrics import cer  # noqa: E402
from live import dashboard  # noqa: E402
from live.stream import LivePipeline  # noqa: E402
from sim.fist import FistParams  # noqa: E402
from sim.generate import ChannelParams, simulate_session  # noqa: E402


@pytest.fixture(scope="module")
def recording(tmp_path_factory: pytest.TempPathFactory):
    s = simulate_session(0, seed=95, fist=FistParams(wpm=20, jitter=0.1), channel=ChannelParams(tone_hz=750.0, snr_db=10.0))
    path = tmp_path_factory.mktemp("dash") / "x.wav"
    write_wav(path, s.audio)
    return s, path


def test_render_file_scrolls_and_shows_the_text(recording, tmp_path: Path) -> None:
    s, wav = recording
    board = dashboard.render_file(LivePipeline("b1"), wav, tmp_path / "dash.png")
    assert (tmp_path / "dash.png").stat().st_size > 20_000
    assert board.spec.shape == (dashboard.MAX_BIN, board.n) and board.env.shape == (board.n,)
    assert np.max(board.env) > 0.8                               # the last marks are on screen
    assert cer(labels_text(s.labels), board.text.get_text().replace("\n", " ")) <= 0.05
    tone = float(board.status.get_text().split("tone ")[1].split(" Hz")[0])
    assert tone == pytest.approx(750, abs=20) and "WPM" in board.status.get_text()  # sim tone drifts <= 2 %


def test_refresh_pulls_from_the_pipeline(recording) -> None:
    _, wav = recording
    pipeline = LivePipeline("b1")
    board = dashboard.Dashboard(pipeline)
    from common.formats import read_wav
    audio, _ = read_wav(wav)
    pipeline.feed(audio[:16000])
    board.refresh()
    assert board.env[-100:].any() or board.spec[:, -100:].max() > -120
    assert board.refresh()                                       # nothing queued: still draws


def test_cli_snapshot(recording, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _, wav = recording
    assert dashboard.main(["--wav", str(wav), "--save-png", str(tmp_path / "d.png"), "--seconds", "5"]) == 0
    assert (tmp_path / "d.png").exists() and "saved" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        dashboard.main(["--save-png", str(tmp_path / "e.png")])
