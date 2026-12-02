"""Serial protocol parser and key-log builder.

Purpose: turn raw ESP32 serial lines (E/H/# protocol, docs/data_format.md)
         plus their laptop arrival times into a valid key log. Malformed lines,
         lost events and clock jumps are counted and skipped, never fatal.
Owner:   Youssef

Inputs:  raw text lines from the serial port, arrival times on the host clock
         (time.perf_counter() seconds).
Outputs: KeyEvent / Heartbeat / Comment messages; KeyLogBuilder with the
         key-log DataFrame (event, t_esp_ms, t_laptop_ms) and counters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

BANNER_PREFIX = "TIRESIAS keyer "


@dataclass(frozen=True)
class KeyEvent:
    seq: int
    t_us: int
    state: int  # 1 = press, 0 = release


@dataclass(frozen=True)
class Heartbeat:
    t_us: int


@dataclass(frozen=True)
class Comment:
    text: str


SerialMessage = KeyEvent | Heartbeat | Comment


def _uint(field_text: str, name: str) -> int:
    if not (field_text.isascii() and field_text.isdigit()):
        raise ValueError(f"{name} {field_text!r} is not a non-negative integer")
    return int(field_text)


def parse_line(line: str) -> SerialMessage:
    """Parse one serial line ('\\r'/'\\n' and outer spaces ignored); ValueError if malformed."""
    text = line.strip()
    if not text:
        raise ValueError("empty line")
    if text.startswith("#"):
        return Comment(text[1:].strip())
    fields = text.split(",")
    if fields[0] == "E":
        if len(fields) != 4:
            raise ValueError(f"key event needs 4 fields E,<seq>,<t_us>,<state>: {text!r}")
        state = _uint(fields[3], "state")
        if state not in (0, 1):
            raise ValueError(f"state must be 0 or 1: {text!r}")
        return KeyEvent(_uint(fields[1], "seq"), _uint(fields[2], "t_us"), state)
    if fields[0] == "H":
        if len(fields) != 2:
            raise ValueError(f"heartbeat needs 2 fields H,<t_us>: {text!r}")
        return Heartbeat(_uint(fields[1], "t_us"))
    raise ValueError(f"unknown line type: {text!r}")


@dataclass
class KeyLogBuilder:
    """Accumulates parsed lines in arrival order; feed() is called from one thread only."""

    rows: list[tuple[str, float, float]] = field(default_factory=list)  # (event, t_esp_ms, host_t_s)
    n_malformed_lines: int = 0
    n_lost_events: int = 0
    firmware_version: str = "unknown"
    clock_went_backwards: bool = False
    _last_seq: int | None = None
    _last_state: int | None = None
    _last_key_us: int = -1
    _last_heartbeat_us: int = -1
    _last_host_s: float = -math.inf

    def feed(self, line: str, host_t_s: float) -> None:
        """Parse one line received at host time host_t_s and keep it if it is valid."""
        if not line.strip():
            return
        try:
            msg = parse_line(line)
        except ValueError:
            self.n_malformed_lines += 1
            return
        if isinstance(msg, Comment):
            if msg.text.startswith(BANNER_PREFIX) and self.firmware_version == "unknown":
                self.firmware_version = msg.text[len(BANNER_PREFIX):].strip() or "unknown"
            return
        host_t_s = max(host_t_s, self._last_host_s)  # arrival order is never allowed to go back
        if isinstance(msg, Heartbeat):
            if msg.t_us < self._last_heartbeat_us:
                self._skip_backwards()
                return
            self._last_heartbeat_us = msg.t_us
            self.rows.append(("heartbeat", msg.t_us / 1000.0, host_t_s))
        else:
            if msg.t_us < self._last_key_us:
                self._skip_backwards()
                return
            if self._last_seq is not None and msg.seq > self._last_seq + 1:
                self.n_lost_events += msg.seq - self._last_seq - 1
            self._last_seq = msg.seq
            if msg.state == self._last_state:  # only possible after lost events
                self.n_malformed_lines += 1
                return
            self._last_state = msg.state
            self._last_key_us = msg.t_us
            self.rows.append(("press" if msg.state else "release", msg.t_us / 1000.0, host_t_s))
        self._last_host_s = host_t_s

    def _skip_backwards(self) -> None:
        """ESP32 time went back (a reset): the session cannot be aligned past this point."""
        self.clock_went_backwards = True
        self.n_malformed_lines += 1

    def counts(self) -> dict[str, int]:
        events = [r[0] for r in self.rows]
        return {
            "n_press": events.count("press"),
            "n_release": events.count("release"),
            "n_heartbeat": events.count("heartbeat"),
            "n_malformed_lines": self.n_malformed_lines,
            "n_lost_events": self.n_lost_events,
        }

    def to_frame(self, first_sample_host_s: float) -> pd.DataFrame:
        """Key log with t_laptop_ms relative to the first audio sample (contract)."""
        return pd.DataFrame({
            "event": pd.Series([r[0] for r in self.rows], dtype=object),
            "t_esp_ms": pd.Series([r[1] for r in self.rows], dtype="float64"),
            "t_laptop_ms": pd.Series([(r[2] - first_sample_host_s) * 1000.0 for r in self.rows],
                                     dtype="float64"),
        })
