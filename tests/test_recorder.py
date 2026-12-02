"""Tests for the recorder: serial parsing, key-log building, fake devices, end-to-end files."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from common import formats
from recorder import record
from recorder.fake import BOOT_NOISE_LINE, FAKE_FIRMWARE_VERSION, FakeKeying
from recorder.protocol import Comment, Heartbeat, KeyEvent, KeyLogBuilder, parse_line


# ---------------------------------------------------------------- parse_line

@pytest.mark.parametrize("line, expected", [
    ("E,0,12345,1\n", KeyEvent(0, 12345, 1)),
    ("E,17,9000000000,0\r\n", KeyEvent(17, 9_000_000_000, 0)),
    ("H,1000000", Heartbeat(1_000_000)),
    ("# TIRESIAS keyer 0.1.0\r\n", Comment("TIRESIAS keyer 0.1.0")),
    ("#resync", Comment("resync")),
])
def test_parse_valid_lines(line: str, expected) -> None:
    assert parse_line(line) == expected


@pytest.mark.parametrize("line", [
    "", "   \r\n", "E,1,2", "E,1,2,3", "E,-1,2,1", "E,a,2,1", "E,1,2.5,1", "E,1,2,1,9",
    "H,", "H,1,2", "H,１２３", "X,1", BOOT_NOISE_LINE, "e,1,2,1",
])
def test_parse_malformed_lines_raise(line: str) -> None:
    with pytest.raises(ValueError):
        parse_line(line)


# ---------------------------------------------------------------- KeyLogBuilder

def test_builder_counts_and_skips_without_crashing() -> None:
    builder = KeyLogBuilder()
    feed = [
        (BOOT_NOISE_LINE, 0.00),         # malformed
        ("# TIRESIAS keyer 0.1.0", 0.01),
        ("", 0.015),                     # blank: ignored, not counted
        ("H,1000000", 0.02),
        ("E,0,1100000,1", 0.10),
        ("E,1,1160000,0", 0.16),
        ("E,4,1300000,1", 0.30),         # seq 2, 3 lost
        ("E,5,1330000,1", 0.33),         # repeated press: skipped
        ("E,6,1360000,0", 0.36),
        ("E,7,5,1", 0.40),               # ESP32 clock went backwards: skipped
        ("H,2000000", 0.35),             # arrived "before" the last kept row: clamped to 0.36
        ("garbage\xff", 0.50),           # malformed
    ]
    for line, t in feed:
        builder.feed(line, t)
    assert builder.firmware_version == "0.1.0"
    assert builder.counts() == {"n_press": 2, "n_release": 2, "n_heartbeat": 2,
                                "n_malformed_lines": 4, "n_lost_events": 2}
    assert builder.clock_went_backwards
    frame = builder.to_frame(first_sample_host_s=0.05)
    checked = formats.validate_key_log(frame)
    assert checked["event"].tolist() == ["heartbeat", "press", "release", "press", "release", "heartbeat"]
    assert checked["t_esp_ms"].tolist()[1] == 1100.0
    assert checked["t_laptop_ms"].tolist()[0] == pytest.approx(-30.0)   # before the first sample
    assert checked["t_laptop_ms"].tolist()[-1] == pytest.approx(310.0)  # clamped to 0.36 s


def test_builder_never_raises_on_random_bytes() -> None:
    rng = np.random.default_rng(0)
    builder = KeyLogBuilder()
    for i in range(500):
        raw = bytes(rng.integers(0, 256, size=int(rng.integers(0, 30)))).decode("ascii", "replace")
        builder.feed(raw, float(i))
    formats.validate_key_log(builder.to_frame(0.0))


def test_port_serial_source_reads_lines_split_across_chunks() -> None:
    builder = KeyLogBuilder()
    source = record.PortSerialSource("loop://")
    source.start(builder, time.perf_counter())
    try:
        source.handle.write(b"# TIRESIAS keyer 0.1.0\nH,1000")
        time.sleep(0.2)
        source.handle.write(b"000\nE,0,1100000,1\nE,1,11600")  # lines cut mid-way
        time.sleep(0.2)
        source.handle.write(b"00,0\n")
        time.sleep(0.3)
    finally:
        source.stop()
    assert builder.firmware_version == "0.1.0"
    assert [r[:2] for r in builder.rows] == [("heartbeat", 1000.0), ("press", 1100.0), ("release", 1160.0)]
    assert builder.n_malformed_lines == 0


# ---------------------------------------------------------------- FakeKeying

def test_fake_keying_timing_and_lines() -> None:
    keying = FakeKeying("E E", wpm=20, duration_s=5.0, drift_ppm=100.0, esp_boot_s=2.0)
    edges = keying.key_edges_s()
    assert len(edges) == 4
    assert edges[1] - edges[0] == pytest.approx(0.060)           # dot at 20 WPM
    assert edges[2] - edges[1] == pytest.approx(7 * 0.060)       # word gap
    assert keying.esp_us(1.0) == round(3.0 * (1 + 100e-6) * 1e6)
    builder = KeyLogBuilder()
    for t, line in keying.serial_lines():
        builder.feed(line, t)
    assert builder.firmware_version == FAKE_FIRMWARE_VERSION
    assert builder.counts() == {"n_press": 2, "n_release": 2, "n_heartbeat": 5,
                                "n_malformed_lines": 1, "n_lost_events": 0}


def test_fake_keying_rejects_text_that_does_not_fit() -> None:
    with pytest.raises(ValueError, match="needs"):
        FakeKeying("PARIS PARIS PARIS", wpm=5, duration_s=3.0)


# ---------------------------------------------------------------- end to end

def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def test_fake_recording_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["--keyer", "K99", "--session", "S01", "--condition", "quiet",
            "--fake-serial", "e e", "--fake-wpm", "10", "--fake-audio", "--seconds", "3",
            "--root", str(tmp_path)]
    assert record.main(argv) == 0
    paths = formats.SessionPaths(tmp_path, "K99_S01_quiet")

    audio, sample_rate = formats.read_wav(paths.wav)
    key_log = formats.read_key_log(paths.key_log)
    meta = formats.read_meta(paths.meta)

    assert sample_rate == 8000
    assert len(audio) / 8000 == pytest.approx(3.0 - 0.05, abs=0.1)  # fake mic starts 50 ms late
    assert meta["text_keyed"] == "E E" and meta["serial_port"] == "fake"
    assert meta["firmware_version"] == FAKE_FIRMWARE_VERSION
    assert meta["native_sample_rate"] == 48000 and meta["audio_time_source"] == "fake"
    assert (meta["n_press"], meta["n_release"], meta["n_malformed_lines"]) == (2, 2, 1)
    assert meta["n_heartbeat"] >= 2

    # The tone must be in the WAV where the key log says the key was down. Fake
    # serial arrival is 1-4 ms late (plus thread wake-up jitter) and the fake
    # sound reaches the mic 30 ms late, so look inside each mark with a margin.
    presses = key_log[key_log.event == "press"].t_laptop_ms.to_numpy() / 1000
    releases = key_log[key_log.event == "release"].t_laptop_ms.to_numpy() / 1000
    for press, release in zip(presses, releases):
        assert release - press == pytest.approx(0.120, abs=0.025)  # dot at 10 WPM
        mark = audio[int((press + 0.04) * 8000):int((release + 0.0) * 8000)]
        gap = audio[int((release + 0.08) * 8000):int((release + 0.5) * 8000)]
        assert rms(mark) > 10 * rms(gap)

    out = capsys.readouterr().out
    assert "key events: 4 (2 press, 2 release)" in out and "dropped lines: 1" in out


def test_recorder_refuses_to_overwrite(tmp_path: Path) -> None:
    argv = ["--keyer", "K99", "--session", "S02", "--condition", "quiet", "--fake-serial", "E",
            "--fake-audio", "--seconds", "1.7", "--root", str(tmp_path)]
    assert record.main(argv) == 0
    assert record.main(argv) == 2


@pytest.mark.parametrize("argv, message", [
    (["--session", "S01", "--condition", "quiet", "--fake-serial", "E"], "--keyer"),
    (["--keyer", "K01", "--session", "S01", "--condition", "quiet", "--text", "E"], "--port"),
    (["--keyer", "K01", "--session", "S01", "--condition", "quiet", "--fake-audio"], "--fake-serial"),
    (["--keyer", "K1", "--session", "S01", "--condition", "quiet", "--fake-serial", "E"], "keyer_id"),
    (["--keyer", "K01", "--session", "S01", "--condition", "quiet", "--fake-serial", "@"], "Morse"),
])
def test_cli_rejects_bad_arguments(argv: list[str], message: str,
                                   capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        record.main(argv)
    assert info.value.code == 2
    assert message in capsys.readouterr().err
