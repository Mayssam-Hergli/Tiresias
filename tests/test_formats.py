"""Tests for common/formats.py: every format round-trips, malformed files are rejected clearly."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from common import formats
from common.formats import FormatError


# ---------------------------------------------------------------- fixtures

def key_log_df() -> pd.DataFrame:
    return pd.DataFrame({
        "event": ["heartbeat", "press", "heartbeat", "release", "press", "release"],
        "t_esp_ms": [10000.012, 10984.311, 11000.009, 11045.87, 11100.5, 11280.25],
        "t_laptop_ms": [-12.5, 1497.9, 1513.0, 1559.1, 1613.75, 1793.5],
    })


def labels_df() -> pd.DataFrame:
    # "A" = dot, gap_symbol, dash; then a letter gap and "E"
    return pd.DataFrame({
        "element": ["dot", "gap_symbol", "dash", "gap_letter", "dot"],
        "t_start_ms": [500.0, 560.0, 620.0, 800.0, 980.0],
        "t_end_ms": [560.0, 620.0, 800.0, 980.0, 1040.0],
    })


def meta_dict() -> dict:
    return {
        "keyer_id": "K03", "session_id": "S01", "condition": "quiet",
        "text_keyed": "THE QUICK BROWN FOX", "mic": "laptop-internal", "distance_cm": 50,
        "date": "2026-12-02",
        "sample_rate": 8000, "native_sample_rate": 48000, "input_device": "Microphone Array",
        "serial_port": "COM5", "firmware_version": "0.1.0", "duration_s": 600.0,
        "n_press": 2, "n_release": 2, "n_heartbeat": 2, "n_malformed_lines": 0, "n_lost_events": 0,
        "notes": "", "some_future_key": [1, 2, 3],
    }


def manifest_df() -> pd.DataFrame:
    return pd.DataFrame({
        "base": ["SIM0001_S01_sim", "SIM0002_S01_sim"],
        "keyer_id": ["SIM0001", "SIM0002"],
        "wpm": [18.5, 31.0],
        "snr_db": [np.nan, -7.25],
        "waveform": ["sine", "square"],
        "impairments": ["none", "noise;fading"],
        "text_keyed": ["NA CQ", "TUNIS, INSAT"],
    })


def write_csv(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------- names and paths

def test_base_name_round_trip() -> None:
    assert formats.make_base("K03", "S01", "quiet") == "K03_S01_quiet"
    assert formats.parse_base("SIM0042_S01_sim") == ("SIM0042", "S01", "sim")


@pytest.mark.parametrize("base, message", [
    ("k03_S01_quiet", "keyer_id"),
    ("K03_S1_quiet", "session_id"),
    ("K03_S01_noisy", "condition"),
    ("K03_S01_sim", "SIM keyers only"),
    ("K03_S01", "expected"),
])
def test_bad_base_names(base: str, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        formats.parse_base(base)


def test_session_paths_layout() -> None:
    paths = formats.SessionPaths(Path("data/synthetic"), "SIM0001_S01_sim")
    assert paths.wav == Path("data/synthetic/raw/SIM0001_S01_sim.wav")
    assert paths.key_log == Path("data/synthetic/raw/SIM0001_S01_sim.csv")
    assert paths.meta == Path("data/synthetic/raw/SIM0001_S01_sim.json")
    assert paths.labels == Path("data/synthetic/aligned/SIM0001_S01_sim.csv")
    assert paths.aligned_meta == Path("data/synthetic/aligned/SIM0001_S01_sim.json")


# ---------------------------------------------------------------- WAV

def test_wav_round_trip_is_exact(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    audio = rng.integers(-32768, 32768, size=8000).astype(np.float32) / 32768.0
    formats.write_wav(tmp_path / "a.wav", audio)
    back, sample_rate = formats.read_wav(tmp_path / "a.wav")
    assert sample_rate == 8000
    assert back.dtype == np.float32
    np.testing.assert_array_equal(back, audio)


def test_wav_writer_clips_and_rejects_bad_input(tmp_path: Path) -> None:
    formats.write_wav(tmp_path / "loud.wav", np.array([2.0, -2.0, 0.5]))
    back, _ = formats.read_wav(tmp_path / "loud.wav")
    np.testing.assert_allclose(back, [32767 / 32768, -1.0, 0.5])
    with pytest.raises(FormatError, match="mono"):
        formats.write_wav(tmp_path / "s.wav", np.zeros((10, 2)))
    with pytest.raises(FormatError, match="8000"):
        formats.write_wav(tmp_path / "r.wav", np.zeros(10), sample_rate=16000)
    with pytest.raises(FormatError, match="NaN"):
        formats.write_wav(tmp_path / "n.wav", np.array([0.0, np.nan]))


@pytest.mark.parametrize("data, rate, subtype, message", [
    (np.zeros((100, 2)), 8000, "PCM_16", "mono"),
    (np.zeros(100), 16000, "PCM_16", "sample rate"),
    (np.zeros(100), 8000, "FLOAT", "PCM_16"),
])
def test_wav_validator_rejects(tmp_path: Path, data: np.ndarray, rate: int, subtype: str,
                               message: str) -> None:
    path = tmp_path / "bad.wav"
    sf.write(str(path), data, rate, subtype=subtype)
    with pytest.raises(FormatError, match=message):
        formats.read_wav(path)


def test_wav_validator_rejects_non_audio(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "fake.wav", "not audio")
    with pytest.raises(FormatError, match="cannot be read"):
        formats.validate_wav(path)


# ---------------------------------------------------------------- key log

def test_key_log_round_trip(tmp_path: Path) -> None:
    formats.write_key_log(tmp_path / "k.csv", key_log_df())
    back = formats.read_key_log(tmp_path / "k.csv")
    pd.testing.assert_frame_equal(back, formats.validate_key_log(key_log_df()))
    assert back["t_esp_ms"].dtype == np.float64


def test_key_log_accepts_integer_times_and_empty_log(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "k.csv", "event,t_esp_ms,t_laptop_ms\nheartbeat,10000,512.4\n")
    assert formats.read_key_log(path)["t_esp_ms"].tolist() == [10000.0]
    empty = write_csv(tmp_path / "e.csv", "event,t_esp_ms,t_laptop_ms\n")
    assert len(formats.read_key_log(empty)) == 0


@pytest.mark.parametrize("text, message", [
    ("event,t_esp_ms\npress,1\n", "missing \\['t_laptop_ms'\\]"),
    ("event,t_esp_ms,t_laptop_ms,extra\npress,1,1,1\n", "unexpected \\['extra'\\]"),
    ("event,t_esp_ms,t_laptop_ms\nPRESS,1,1\n", "line 2 has 'PRESS'"),
    ("event,t_esp_ms,t_laptop_ms\npress,abc,1\n", "'t_esp_ms' must be a finite number; CSV line 2"),
    ("event,t_esp_ms,t_laptop_ms\npress,1,\n", "'t_laptop_ms' must be a finite number"),
    ("event,t_esp_ms,t_laptop_ms\npress,1,5\nrelease,2,4\n", "arrival order"),
    ("event,t_esp_ms,t_laptop_ms\npress,5,1\nrelease,2,2\n", "goes backwards at CSV line 3"),
    ("event,t_esp_ms,t_laptop_ms\npress,1,1\nheartbeat,2,2\npress,3,3\n", "alternate; CSV line 4"),
    ("", "not a readable CSV"),
])
def test_key_log_rejects(tmp_path: Path, text: str, message: str) -> None:
    path = write_csv(tmp_path / "bad.csv", text)
    with pytest.raises(FormatError, match=message) as info:
        formats.read_key_log(path)
    assert str(path) in str(info.value)


# ---------------------------------------------------------------- labels

def test_labels_round_trip_and_text(tmp_path: Path) -> None:
    formats.write_labels(tmp_path / "l.csv", labels_df())
    back = formats.read_labels(tmp_path / "l.csv")
    pd.testing.assert_frame_equal(back, formats.validate_labels(labels_df()))
    assert formats.labels_text(back) == "AE"


def test_labels_round_trip_keeps_full_float_precision(tmp_path: Path) -> None:
    df = labels_df()
    df.loc[0, "t_end_ms"] = df.loc[1, "t_start_ms"] = 560.1234567891234
    formats.write_labels(tmp_path / "l.csv", df)
    assert formats.read_labels(tmp_path / "l.csv")["t_end_ms"][0] == 560.1234567891234


def test_empty_labels_are_valid(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "l.csv", "element,t_start_ms,t_end_ms\n")
    assert len(formats.read_labels(path)) == 0


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.assign(element=["dit"] + list(d.element[1:])), "element must be one of"),
    (lambda d: d.drop(columns="t_end_ms"), "missing"),
    (lambda d: d.assign(t_start_ms=[-1.0] + list(d.t_start_ms[1:])), ">= 0"),
    (lambda d: d.iloc[1:], "first and last rows must be marks"),
    (lambda d: d.iloc[:-1], "first and last rows must be marks"),
    (lambda d: d.assign(t_end_ms=[500.0] + list(d.t_end_ms[1:])), "must be > t_start_ms"),
    (lambda d: d.assign(t_start_ms=[500.0, 561.0] + list(d.t_start_ms[2:])), "contiguous; CSV line 3"),
    (lambda d: d.assign(element=["dot", "dash", "dash", "gap_letter", "dot"]), "alternate"),
])
def test_labels_reject(mutate, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        formats.validate_labels(mutate(labels_df()))


# ---------------------------------------------------------------- metadata

def test_meta_round_trip_keeps_unknown_keys(tmp_path: Path) -> None:
    formats.write_meta(tmp_path / "m.json", meta_dict())
    assert formats.read_meta(tmp_path / "m.json") == meta_dict()


def test_meta_writer_accepts_numpy_values(tmp_path: Path) -> None:
    meta = meta_dict() | {"duration_s": np.float64(12.5), "n_press": np.int64(3),
                          "fist": {"wpm": np.float32(20.0), "gaps": np.array([1.0, 2.0])}}
    formats.write_meta(tmp_path / "m.json", meta)
    back = formats.read_meta(tmp_path / "m.json")
    assert back["duration_s"] == 12.5 and back["n_press"] == 3 and back["fist"]["gaps"] == [1.0, 2.0]


def test_sim_meta_may_have_null_distance() -> None:
    meta = meta_dict() | {"keyer_id": "SIM0001", "condition": "sim", "mic": "synthetic",
                          "distance_cm": None}
    formats.validate_meta(meta)


@pytest.mark.parametrize("change, message", [
    ({"keyer_id": None}, "missing required key"),
    ({"condition": "noisy"}, "condition"),
    ({"keyer_id": "K3"}, "keyer_id"),
    ({"keyer_id": "SIM0001"}, "SIM keyers only"),
    ({"text_keyed": "HELLO @"}, "text_keyed"),
    ({"distance_cm": None}, "null only for condition 'sim'"),
    ({"distance_cm": "50"}, "distance_cm must be a number"),
    ({"date": "02/12/2026"}, "ISO 8601"),
    ({"n_press": -1}, "'n_press' must be of type count"),
    ({"duration_s": "long"}, "'duration_s' must be of type number"),
    ({"sample_rate": 16000}, "sample_rate must be 8000"),
])
def test_meta_rejects(change: dict, message: str) -> None:
    meta = meta_dict() | change
    if change == {"keyer_id": None}:
        del meta["keyer_id"]
    with pytest.raises(FormatError, match=message):
        formats.validate_meta(meta)


def test_meta_rejects_broken_json(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "m.json", "{not json")
    with pytest.raises(FormatError, match="not valid JSON"):
        formats.read_meta(path)


# ---------------------------------------------------------------- manifest

def test_manifest_round_trip_keeps_na_text_and_empty_snr(tmp_path: Path) -> None:
    formats.write_manifest(tmp_path / "manifest.csv", manifest_df())
    back = formats.read_manifest(tmp_path / "manifest.csv")
    pd.testing.assert_frame_equal(back, formats.validate_manifest(manifest_df()))
    assert back["text_keyed"][0] == "NA CQ" and np.isnan(back["snr_db"][0])


@pytest.mark.parametrize("change, message", [
    ({"keyer_id": ["SIM0009", "SIM0002"]}, "does not match base"),
    ({"waveform": ["saw", "sine"]}, "waveform"),
    ({"wpm": [0.0, 20.0]}, "wpm must be positive"),
    ({"snr_db": ["loud", 3.0]}, "'snr_db' must be a finite number"),
])
def test_manifest_rejects(change: dict, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        formats.validate_manifest(manifest_df().assign(**change))
