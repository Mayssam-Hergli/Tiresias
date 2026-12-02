"""Tests for alignment/align.py: clock fit, lag + drift recovery, labels vs simulator truth, CLI."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alignment import align as al
from common import formats
from common.morse import MARKS, nominal_timing
from sim.fist import ClockParams, FistParams, labels_to_key_log, simulate_keying
from sim.generate import ChannelParams, render_audio, simulate_session, write_session
from sim.text import random_text

FS = 8000


def mark_array(labels: pd.DataFrame) -> np.ndarray:
    return labels[labels.element.isin(MARKS)][["t_start_ms", "t_end_ms"]].to_numpy()


# ---------------------------------------------------------------- clock fit

def heartbeat_log(drift_ppm: float, boot_s: float, rng: np.random.Generator,
                  n: int = 600, outliers: int = 0) -> pd.DataFrame:
    t = np.arange(n) * 1000.0                                   # laptop ms of each print
    t_esp = (t + boot_s * 1000) * (1 + drift_ppm * 1e-6)
    latency = 1.0 + rng.exponential(3.0, size=n)              # one-sided, >= 1 ms
    latency[rng.choice(n, size=outliers, replace=False)] += 150.0  # USB hiccups
    return pd.DataFrame({"event": ["heartbeat"] * n, "t_esp_ms": t_esp, "t_laptop_ms": t + latency})


@pytest.mark.parametrize("drift_ppm", [-50.0, 0.0, 35.0])
def test_fit_clock_recovers_drift_and_the_low_latency_line(drift_ppm: float) -> None:
    log = heartbeat_log(drift_ppm, boot_s=4321.0, rng=np.random.default_rng(0), outliers=20)
    fit = al.fit_clock(log)
    true_slope = 1 / (1 + drift_ppm * 1e-6)
    assert (fit.drift_ppm - (true_slope - 1) * 1e6) == pytest.approx(0.0, abs=0.5)
    predicted = al.esp_to_laptop(log.t_esp_ms.to_numpy(), fit)
    print_times = np.arange(600) * 1000.0
    assert np.median(predicted - print_times) == pytest.approx(1.0, abs=1.0)  # ~ minimum latency


def test_fit_clock_with_too_few_points_fits_an_offset_only() -> None:
    log = pd.DataFrame({"event": ["heartbeat"], "t_esp_ms": [5000.0], "t_laptop_ms": [12.0]})
    fit = al.fit_clock(log)
    assert fit.drift_ppm == 0.0 and al.esp_to_laptop(np.array([5000.0]), fit)[0] == pytest.approx(12.0)
    with pytest.raises(al.AlignmentError, match="empty"):
        al.fit_clock(log.iloc[:0])


def test_events_to_intervals_drops_unpaired_events() -> None:
    log = pd.DataFrame({"event": ["release", "press", "heartbeat", "release", "press"],
                        "t_esp_ms": [1.0, 2.0, 2.5, 3.0, 4.0], "t_laptop_ms": [1.0, 2.0, 2.5, 3.0, 4.0]})
    fit = al.ClockFit(0.0, 0.0, 0.0, 5)
    np.testing.assert_array_equal(al.events_to_intervals(log, fit), [[2.0, 3.0]])


# ---------------------------------------------------------------- end to end on simulated sessions

def test_alignment_recovers_the_simulator_labels() -> None:
    """30 random sessions (all impairments, -15..+20 dB): exact sequence, ms-accurate edges."""
    exact, n = 0, 30
    for index in range(n):
        s = simulate_session(index, seed=101)
        labels, a = al.align_arrays(s.audio, s.key_log, s.meta["text_keyed"])
        formats.validate_labels(labels)
        exact += list(labels.element) == list(s.labels.element)
        truth, got = mark_array(s.labels), mark_array(labels)
        assert len(got) == len(truth)
        durations_error = np.abs(np.diff(got, axis=1) - np.diff(truth, axis=1)).max()
        assert durations_error < 0.1                                   # durations are exact
        echo = "echo" in s.meta["channel"]["impairments"]
        assert np.abs(got - truth).max() < (8.0 if echo else 3.0), index  # reverb blurs edges
    assert exact >= n - 1


def test_alignment_tracks_a_drifting_audio_clock() -> None:
    """2 min keyed, sound card 80 ppm slow against perf_counter: a constant lag would be 10 ms off."""
    rng = np.random.default_rng(3)
    fist = FistParams(wpm=20, jitter=0.1)
    text = random_text(rng, target_units=115_000 / 60)
    labels = simulate_keying(text, fist, rng, start_ms=700.0)
    n = int((labels.t_end_ms.iloc[-1] + 1500) / 1000 * FS)
    audio, _, _ = render_audio(labels, n, ChannelParams(snr_db=0.0), rng, [])
    key_log = labels_to_key_log(labels, n / FS, ClockParams(drift_ppm=30.0, acoustic_delay_ms=25.0), rng)
    key_log["t_laptop_ms"] *= 1 + 80e-6
    got, a = al.align_arrays(audio, key_log, text)
    assert a["n_windows"] >= 5
    assert a["lag_drift_ppm"] == pytest.approx(-80.0, abs=10.0)
    assert np.abs(mark_array(got) - mark_array(labels)).max() < 2.0
    assert list(got.element) == list(labels.element)


def test_alignment_fails_clearly_without_a_tone() -> None:
    s = simulate_session(0, seed=1)
    with pytest.raises(al.AlignmentError, match="silent"):
        al.align_arrays(np.zeros_like(s.audio), s.key_log, s.meta["text_keyed"])


# ---------------------------------------------------------------- labels from intervals

def intervals_for(text: str, letter_gap_units: float, unit: float = 60.0) -> np.ndarray:
    """Zero-jitter marks of `text` with every letter gap set to letter_gap_units."""
    rows = nominal_timing(text, 1200 / unit, start_ms=1000.0)
    marks, t = [], 1000.0
    for element, start, end in rows:
        length = (end - start) if element != "gap_letter" else letter_gap_units * unit
        if element in MARKS:
            marks.append((t, t + length))
        t += length
    return np.array(marks)


def test_text_hint_resolves_ambiguous_letter_gaps() -> None:
    marks = intervals_for("SOS", letter_gap_units=1.6)  # letter gaps barely longer than symbol gaps
    _, blind = al.intervals_to_labels(marks, 10_000.0, text_keyed="")
    assert blind["text_decoded"] == al.UNKNOWN_CHAR       # 9 dots/dashes read as one letter
    labels, hinted = al.intervals_to_labels(marks, 10_000.0, text_keyed="SOS")
    assert hinted["text_decoded"] == "SOS" and hinted["text_cer"] == 0.0
    assert formats.labels_text(labels) == "SOS"


def test_text_hint_never_changes_the_marks() -> None:
    marks = intervals_for("PARIS", letter_gap_units=3.0)
    _, info = al.intervals_to_labels(marks, 10_000.0, text_keyed="PARIS PARIS")
    assert info["text_decoded"] == "PARIS"                 # the keyer only sent it once
    assert info["text_cer"] == pytest.approx(6 / 11)


def test_marks_outside_the_audio_are_dropped() -> None:
    marks = np.array([[-50.0, 10.0], [100.0, 160.0], [220.0, 400.0], [9_990.0, 10_100.0]])
    labels, info = al.intervals_to_labels(marks, 10_000.0)
    assert info["n_marks_dropped"] == 2 and info["n_marks"] == 2
    assert labels.t_start_ms.iloc[0] == 100.0 and labels.t_end_ms.iloc[-1] == 400.0


# ---------------------------------------------------------------- files and CLI

def test_cli_aligns_raw_sessions_and_keeps_exact_labels(tmp_path: Path,
                                                        capsys: pytest.CaptureFixture[str]) -> None:
    for index in range(3):
        write_session(simulate_session(index, seed=7), tmp_path)
    paths = formats.SessionPaths(tmp_path, "SIM0001_S01_sim")
    exact = formats.read_labels(paths.labels)
    paths.labels.unlink()
    paths.aligned_meta.unlink()             # session 1 now looks like a fresh recording

    assert al.main(["--all", "--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.count("exact labels already there") == 2
    assert "SIM0001_S01_sim: " in out and "text CER 0.0%" in out
    aligned = formats.read_labels(paths.labels)
    assert list(aligned.element) == list(exact.element)
    alignment = formats.read_meta(paths.aligned_meta)["alignment"]
    assert alignment["method"] == "xcorr" and alignment["n_marks"] == len(mark_array(exact))

    assert al.main(["SIM0002_S01_sim", "--root", str(tmp_path), "--force"]) == 0
    assert formats.read_meta(formats.SessionPaths(tmp_path, "SIM0002_S01_sim").aligned_meta)[
        "alignment"]["method"] == "xcorr"


def test_cli_reports_failures(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert al.main(["K01_S01_quiet", "--root", str(tmp_path)]) == 1
    assert "FAILED" in capsys.readouterr().err
