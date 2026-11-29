"""Read, write and validate every data file of the contract.

Purpose: one implementation of docs/data_format.md, so the recorder,
         simulator, alignment, dataset loader and evaluation never parse files
         on their own. Every reader validates; every writer validates first.
         A broken file raises FormatError naming the file and the problem.
Owner:   shared (Mayssam + Youssef), maintained by Youssef

Inputs:  paths; DataFrames / dicts / arrays to write.
Outputs: WAV audio (float32, 8 kHz), key log, labels and manifest DataFrames,
         metadata dicts, session base names and paths.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pandas as pd
import soundfile as sf

from common.morse import ELEMENTS, MARKS, elements_to_text, normalize_text

SAMPLE_RATE = 8_000
CONDITIONS: tuple[str, ...] = ("quiet", "talking", "music", "far", "sim")
KEY_EVENTS: tuple[str, ...] = ("press", "release", "heartbeat")
KEY_LOG_COLUMNS: tuple[str, ...] = ("event", "t_esp_ms", "t_laptop_ms")
LABEL_COLUMNS: tuple[str, ...] = ("element", "t_start_ms", "t_end_ms")
MANIFEST_COLUMNS: tuple[str, ...] = (
    "base", "keyer_id", "wpm", "snr_db", "waveform", "impairments", "text_keyed",
)
WAVEFORMS: tuple[str, ...] = ("sine", "square")
CONTIGUITY_TOL_MS = 1e-6

KEYER_RE = re.compile(r"^(K\d{2}|SIM\d{4})$")
SESSION_RE = re.compile(r"^S\d{2}$")

REQUIRED_META: tuple[str, ...] = (
    "keyer_id", "session_id", "condition", "text_keyed", "mic", "distance_cm", "date",
)
# Optional metadata keys and the JSON types they must have.
OPTIONAL_META: dict[str, str] = {
    "sample_rate": "int", "native_sample_rate": "number", "input_device": "str",
    "serial_port": "str", "firmware_version": "str", "duration_s": "number",
    "n_press": "count", "n_release": "count", "n_heartbeat": "count",
    "n_malformed_lines": "count", "n_lost_events": "count", "notes": "str",
    "fist": "dict", "clock": "dict", "channel": "dict", "alignment": "dict", "seed": "int",
}


class FormatError(ValueError):
    """A data file (or object about to be written) breaks docs/data_format.md."""


def _fail(source: str, message: str) -> NoReturn:
    raise FormatError(f"{source}: {message}")


# ---------------------------------------------------------------- names and paths

def make_base(keyer_id: str, session_id: str, condition: str) -> str:
    """'{keyer_id}_{session_id}_{condition}', after checking each part."""
    _check_keyer_session_condition(keyer_id, session_id, condition, "session name")
    return f"{keyer_id}_{session_id}_{condition}"


def parse_base(base: str) -> tuple[str, str, str]:
    """'K03_S01_quiet' -> ('K03', 'S01', 'quiet'); FormatError if malformed."""
    parts = base.split("_")
    if len(parts) != 3:
        _fail(f"session name {base!r}", "expected {keyer_id}_{session_id}_{condition}")
    keyer_id, session_id, condition = parts
    _check_keyer_session_condition(keyer_id, session_id, condition, f"session name {base!r}")
    return keyer_id, session_id, condition


def _check_keyer_session_condition(keyer_id: str, session_id: str, condition: str,
                                   source: str) -> None:
    if not isinstance(keyer_id, str) or not KEYER_RE.match(keyer_id):
        _fail(source, f"keyer_id {keyer_id!r} must look like K03 or SIM0001")
    if not isinstance(session_id, str) or not SESSION_RE.match(session_id):
        _fail(source, f"session_id {session_id!r} must look like S01")
    if condition not in CONDITIONS:
        _fail(source, f"condition {condition!r} must be one of {CONDITIONS}")
    if keyer_id.startswith("SIM") != (condition == "sim"):
        _fail(source, f"condition 'sim' is for SIM keyers only (got {keyer_id!r}, {condition!r})")


@dataclass(frozen=True)
class SessionPaths:
    """File locations of one session under a data root (data/ or data/synthetic/)."""

    root: Path
    base: str

    @property
    def wav(self) -> Path:
        return self.root / "raw" / f"{self.base}.wav"

    @property
    def key_log(self) -> Path:
        return self.root / "raw" / f"{self.base}.csv"

    @property
    def meta(self) -> Path:
        return self.root / "raw" / f"{self.base}.json"

    @property
    def labels(self) -> Path:
        return self.root / "aligned" / f"{self.base}.csv"

    @property
    def aligned_meta(self) -> Path:
        return self.root / "aligned" / f"{self.base}.json"


# ---------------------------------------------------------------- WAV

def float_to_pcm16(audio: np.ndarray) -> np.ndarray:
    """float audio in [-1, 1] -> int16 (clipped, rounded, x * 32768)."""
    scaled = np.round(np.asarray(audio, dtype=np.float64) * 32768.0)
    return np.clip(scaled, -32768, 32767).astype(np.int16)


def write_wav(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Write mono float audio as 8 kHz 16-bit PCM WAV."""
    audio = np.asarray(audio)
    source = f"WAV {path}"
    if audio.ndim != 1:
        _fail(source, f"audio must be mono (1-D), got shape {audio.shape}")
    if sample_rate != SAMPLE_RATE:
        _fail(source, f"sample rate must be {SAMPLE_RATE} Hz, got {sample_rate}")
    if not np.all(np.isfinite(audio)):
        _fail(source, "audio contains NaN or inf")
    sf.write(str(path), float_to_pcm16(audio), sample_rate, subtype="PCM_16", format="WAV")


def validate_wav(path: Path) -> None:
    """Check that a file is a mono 8 kHz 16-bit PCM WAV."""
    source = f"WAV {path}"
    try:
        info = sf.info(str(path))
    except Exception as exc:  # soundfile raises several types for unreadable files
        _fail(source, f"cannot be read as audio ({exc})")
    if info.format != "WAV":
        _fail(source, f"container must be WAV, got {info.format}")
    if info.channels != 1:
        _fail(source, f"must be mono, got {info.channels} channels")
    if info.samplerate != SAMPLE_RATE:
        _fail(source, f"sample rate must be {SAMPLE_RATE} Hz, got {info.samplerate}")
    if info.subtype != "PCM_16":
        _fail(source, f"sample format must be PCM_16, got {info.subtype}")


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Validate, then return (audio float32 in [-1, 1], sample_rate)."""
    validate_wav(path)
    audio, sample_rate = sf.read(str(path), dtype="float32")
    return audio, int(sample_rate)


# ---------------------------------------------------------------- shared CSV helpers

def _read_csv(path: Path, kind: str) -> pd.DataFrame:
    """Read a CSV keeping every cell as text ('NA' is a word, not a missing value)."""
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        _fail(f"{kind} {path}", f"not a readable CSV ({exc})")


def _check_columns(df: pd.DataFrame, expected: tuple[str, ...], source: str) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        _fail(source, f"expected a DataFrame, got {type(df).__name__}")
    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in expected]
    if missing or extra:
        _fail(source, f"columns must be {','.join(expected)} "
                      f"(missing {missing}, unexpected {extra})")
    return df.loc[:, list(expected)].reset_index(drop=True)


def _numeric(df: pd.DataFrame, column: str, source: str, allow_nan: bool = False) -> np.ndarray:
    raw = df[column]
    values = pd.to_numeric(raw, errors="coerce").astype(np.float64).to_numpy()
    blank = raw.astype(str).str.strip().eq("") | raw.isna()
    bad = ~np.isfinite(values) & ~(allow_nan & blank.to_numpy())
    if bad.any():
        i = int(np.argmax(bad))
        _fail(source, f"column {column!r} must be a finite number; CSV line {i + 2} has {raw.iloc[i]!r}")
    return values


def _strings(df: pd.DataFrame, column: str) -> pd.Series:
    return df[column].astype(str)


# ---------------------------------------------------------------- key log

def validate_key_log(df: pd.DataFrame, source: str = "key log") -> pd.DataFrame:
    """Check a key log and return it normalized (event: str, times: float64)."""
    df = _check_columns(df, KEY_LOG_COLUMNS, source)
    events = _strings(df, "event")
    bad = ~events.isin(KEY_EVENTS)
    if bad.any():
        i = int(np.argmax(bad.to_numpy()))
        _fail(source, f"event must be one of {KEY_EVENTS}; CSV line {i + 2} has {events.iloc[i]!r}")
    t_esp = _numeric(df, "t_esp_ms", source)
    t_laptop = _numeric(df, "t_laptop_ms", source)

    if len(t_laptop) > 1 and np.any(np.diff(t_laptop) < 0):
        i = int(np.argmax(np.diff(t_laptop) < 0)) + 1
        _fail(source, f"rows must be in arrival order: t_laptop_ms decreases at CSV line {i + 2}")
    is_key = (events != "heartbeat").to_numpy()
    for name, mask in (("press/release", is_key), ("heartbeat", ~is_key)):
        idx = np.flatnonzero(mask)
        if len(idx) > 1 and np.any(np.diff(t_esp[idx]) < 0):
            i = idx[int(np.argmax(np.diff(t_esp[idx]) < 0)) + 1]
            _fail(source, f"{name} t_esp_ms goes backwards at CSV line {i + 2} (ESP32 reset?)")
    key_events = events[is_key].to_numpy()
    repeated = np.flatnonzero(key_events[1:] == key_events[:-1])
    if len(repeated):
        i = np.flatnonzero(is_key)[repeated[0] + 1]
        _fail(source, f"press and release must alternate; CSV line {i + 2} repeats {key_events[repeated[0]]!r}")

    return pd.DataFrame({"event": events.to_numpy(dtype=object),
                         "t_esp_ms": t_esp, "t_laptop_ms": t_laptop})


def read_key_log(path: Path) -> pd.DataFrame:
    return validate_key_log(_read_csv(path, "key log"), source=f"key log {path}")


def write_key_log(path: Path, df: pd.DataFrame) -> None:
    validate_key_log(df, source=f"key log {path}").to_csv(path, index=False)


# ---------------------------------------------------------------- labels

def validate_labels(df: pd.DataFrame, source: str = "labels") -> pd.DataFrame:
    """Check aligned labels (contiguous, alternating, start/end on a mark) and normalize them."""
    df = _check_columns(df, LABEL_COLUMNS, source)
    elements = _strings(df, "element")
    bad = ~elements.isin(ELEMENTS)
    if bad.any():
        i = int(np.argmax(bad.to_numpy()))
        _fail(source, f"element must be one of {ELEMENTS}; CSV line {i + 2} has {elements.iloc[i]!r}")
    start = _numeric(df, "t_start_ms", source)
    end = _numeric(df, "t_end_ms", source)
    if len(df) == 0:
        return pd.DataFrame({"element": pd.Series([], dtype=object),
                             "t_start_ms": start, "t_end_ms": end})

    if start[0] < 0:
        _fail(source, f"times must be >= 0 on the audio timeline; CSV line 2 starts at {start[0]}")
    if np.any(end <= start):
        i = int(np.argmax(end <= start))
        _fail(source, f"t_end_ms must be > t_start_ms; CSV line {i + 2} has {start[i]} -> {end[i]}")
    gaps = np.abs(start[1:] - end[:-1]) > CONTIGUITY_TOL_MS
    if gaps.any():
        i = int(np.argmax(gaps)) + 1
        _fail(source, f"rows must be contiguous; CSV line {i + 2} starts at {start[i]} "
                      f"but the previous row ends at {end[i - 1]}")
    is_mark = elements.isin(MARKS).to_numpy()
    if not is_mark[0] or not is_mark[-1]:
        _fail(source, "the first and last rows must be marks (dot/dash)")
    same = np.flatnonzero(is_mark[1:] == is_mark[:-1])
    if len(same):
        i = same[0] + 1
        _fail(source, f"marks and gaps must alternate; CSV line {i + 2} follows another "
                      f"{'mark' if is_mark[i] else 'gap'}")
    return pd.DataFrame({"element": elements.to_numpy(dtype=object),
                         "t_start_ms": start, "t_end_ms": end})


def read_labels(path: Path) -> pd.DataFrame:
    return validate_labels(_read_csv(path, "labels"), source=f"labels {path}")


def write_labels(path: Path, df: pd.DataFrame) -> None:
    validate_labels(df, source=f"labels {path}").to_csv(path, index=False)


def labels_text(df: pd.DataFrame, unknown: str | None = None) -> str:
    """The text spelled by a labels table (the training/scoring target)."""
    return elements_to_text(df["element"], unknown=unknown)


# ---------------------------------------------------------------- metadata

def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_type(value: Any, kind: str) -> bool:
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "count":
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0
    if kind == "number":
        return _is_number(value)
    if kind == "str":
        return isinstance(value, str)
    if kind == "dict":
        return isinstance(value, dict)
    raise ValueError(f"unknown type tag {kind!r}")


def validate_meta(meta: dict[str, Any], source: str = "metadata") -> dict[str, Any]:
    """Check required keys, their values, and the types of known optional keys."""
    if not isinstance(meta, dict):
        _fail(source, f"must be a JSON object, got {type(meta).__name__}")
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        _fail(source, f"missing required key(s) {missing}")
    _check_keyer_session_condition(meta["keyer_id"], meta["session_id"], meta["condition"], source)
    for key in ("text_keyed", "mic", "date"):
        if not isinstance(meta[key], str):
            _fail(source, f"{key!r} must be a string, got {meta[key]!r}")
    try:
        normalize_text(meta["text_keyed"])
    except ValueError as exc:
        _fail(source, f"text_keyed: {exc}")
    distance = meta["distance_cm"]
    if distance is None:
        if meta["condition"] != "sim":
            _fail(source, "distance_cm may be null only for condition 'sim'")
    elif not _is_number(distance) or distance < 0:
        _fail(source, f"distance_cm must be a number >= 0, got {distance!r}")
    try:
        datetime.fromisoformat(meta["date"])
    except ValueError:
        _fail(source, f"date must be ISO 8601 (e.g. 2026-12-02), got {meta['date']!r}")
    for key, kind in OPTIONAL_META.items():
        if key in meta and not _check_type(meta[key], kind):
            _fail(source, f"optional key {key!r} must be of type {kind}, got {meta[key]!r}")
    if meta.get("sample_rate", SAMPLE_RATE) != SAMPLE_RATE:
        _fail(source, f"sample_rate must be {SAMPLE_RATE}, got {meta['sample_rate']}")
    return dict(meta)


def _json_default(value: Any) -> Any:
    """Let numpy scalars/arrays and paths through json.dump."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def read_meta(path: Path) -> dict[str, Any]:
    try:
        meta = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        _fail(f"metadata {path}", f"not valid JSON ({exc})")
    return validate_meta(meta, source=f"metadata {path}")


def write_meta(path: Path, meta: dict[str, Any]) -> None:
    # Round-trip through JSON first so numpy values are validated as plain numbers.
    plain = json.loads(json.dumps(meta, default=_json_default))
    validate_meta(plain, source=f"metadata {path}")
    Path(path).write_text(json.dumps(plain, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- manifest (data/synthetic/)

def validate_manifest(df: pd.DataFrame, source: str = "manifest") -> pd.DataFrame:
    """Check the simulator manifest; snr_db may be empty (noise-free session)."""
    df = _check_columns(df, MANIFEST_COLUMNS, source)
    strings = {c: _strings(df, c) for c in ("base", "keyer_id", "waveform", "impairments", "text_keyed")}
    for i, (base, keyer_id) in enumerate(zip(strings["base"], strings["keyer_id"])):
        parsed_keyer, _, _ = parse_base(base)
        if parsed_keyer != keyer_id:
            _fail(source, f"CSV line {i + 2}: keyer_id {keyer_id!r} does not match base {base!r}")
    bad = ~strings["waveform"].isin(WAVEFORMS)
    if bad.any():
        i = int(np.argmax(bad.to_numpy()))
        _fail(source, f"waveform must be one of {WAVEFORMS}; CSV line {i + 2} has {strings['waveform'].iloc[i]!r}")
    wpm = _numeric(df, "wpm", source)
    if np.any(wpm <= 0):
        _fail(source, "wpm must be positive")
    snr = _numeric(df, "snr_db", source, allow_nan=True)
    return pd.DataFrame({
        "base": strings["base"].to_numpy(dtype=object),
        "keyer_id": strings["keyer_id"].to_numpy(dtype=object),
        "wpm": wpm, "snr_db": snr,
        "waveform": strings["waveform"].to_numpy(dtype=object),
        "impairments": strings["impairments"].to_numpy(dtype=object),
        "text_keyed": strings["text_keyed"].to_numpy(dtype=object),
    })


def read_manifest(path: Path) -> pd.DataFrame:
    return validate_manifest(_read_csv(path, "manifest"), source=f"manifest {path}")


def write_manifest(path: Path, df: pd.DataFrame) -> None:
    validate_manifest(df, source=f"manifest {path}").to_csv(path, index=False)
