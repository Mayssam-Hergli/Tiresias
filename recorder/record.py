"""Record one session: microphone audio and the ESP32 key log, together.

Purpose: capture mic audio and every serial event (press / release / heartbeat),
         stamp each event with its laptop arrival time, then save everything
         with the session metadata.
Owner:   Youssef

Inputs:  microphone (sounddevice, 8 kHz mono), ESP32 serial port (pyserial,
         lines "P <ms>" / "R <ms>" / "H <ms>"), session info (keyer_id,
         session_id, condition, text_keyed, mic, distance_cm).
Outputs: data/raw/{keyer_id}_{session_id}_{condition}.wav  (8 kHz mono PCM16)
         data/raw/{keyer_id}_{session_id}_{condition}.csv  (event, t_esp_ms, t_laptop_ms)
         data/raw/{keyer_id}_{session_id}_{condition}.json (metadata)
         See docs/data_format.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_RATE = 8_000
SERIAL_BAUD = 115_200
CONDITIONS = ("quiet", "talking", "music", "far")
EVENTS = {"P": "press", "R": "release", "H": "heartbeat"}


@dataclass
class SessionInfo:
    keyer_id: str
    session_id: str
    condition: str
    text_keyed: str
    mic: str
    distance_cm: float
    date: str  # ISO 8601


class SerialKeyLogger:
    """Reads event lines from the ESP32 in a background thread. Each line
    becomes a row (event, t_esp_ms, t_laptop_ms); t_laptop_ms is the arrival
    time in ms since recorder start. No clock correction here (align.py does it)."""

    def __init__(self, port: str, baud: int = SERIAL_BAUD) -> None:
        raise NotImplementedError

    def start(self, t0_laptop: float) -> None:
        raise NotImplementedError

    def stop(self) -> pd.DataFrame:
        """Stop reading and return the key log (event, t_esp_ms, t_laptop_ms)."""
        raise NotImplementedError


class AudioRecorder:
    """Records mono 8 kHz audio from the default (or given) input device."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, device: int | str | None = None) -> None:
        raise NotImplementedError

    def start(self) -> float:
        """Start recording; return the laptop time of the first sample (t0)."""
        raise NotImplementedError

    def stop(self) -> np.ndarray:
        raise NotImplementedError


def session_basename(info: SessionInfo) -> str:
    """Return '{keyer_id}_{session_id}_{condition}'."""
    raise NotImplementedError


def save_session(info: SessionInfo, audio: np.ndarray, key_log: pd.DataFrame, out_dir: Path) -> None:
    """Write the .wav, .csv and .json files for one session."""
    raise NotImplementedError


def record_session(info: SessionInfo, serial_port: str, out_dir: Path = Path("data/raw"),
                   duration_s: float | None = None) -> None:
    """Record until duration_s elapses (or Ctrl+C), then save everything."""
    raise NotImplementedError


def main() -> None:
    """CLI: python -m recorder.record --keyer K01 --session S01 --condition quiet ..."""
    # TODO: argparse
    raise NotImplementedError


if __name__ == "__main__":
    main()
