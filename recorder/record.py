"""Record one session: microphone audio and the ESP32 key log, together.

Purpose: capture mic audio and every serial line (key events, heartbeats) at
         the same time, stamp both on one host clock (time.perf_counter), then
         save the WAV, key-log CSV and metadata JSON of docs/data_format.md.
Owner:   Youssef

Inputs:  microphone (sounddevice, the device's native rate, resampled to
         8 kHz with resample_poly), ESP32 serial port (pyserial, E/H/# lines),
         session info. For tests: a fake ESP32 (--fake-serial) and a fake
         microphone (--fake-audio), see recorder/fake.py.
Outputs: {root}/raw/{keyer_id}_{session_id}_{condition}.wav / .csv / .json,
         and a printed summary.

CLI (from the repo root):
  python -m recorder.record --keyer K03 --session S01 --condition quiet \\
      --text "CQ CQ DE K03" --distance-cm 50 --port COM5 --seconds 600
  python -m recorder.record --list-devices
  python -m recorder.record --keyer K99 --session S01 --condition quiet \\
      --fake-serial "CQ DE K99" --fake-wpm 18 --seconds 10 [--fake-audio]
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from math import gcd
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from scipy.signal import resample_poly

from common.formats import (SAMPLE_RATE, FormatError, SessionPaths, make_base, write_key_log,
                            write_meta, write_wav)
from common.morse import normalize_text
from recorder.fake import FakeKeying
from recorder.protocol import KeyLogBuilder

SERIAL_BAUD = 115_200
Clock = Callable[[], float]


@dataclass
class SessionInfo:
    keyer_id: str
    session_id: str
    condition: str
    text_keyed: str
    mic: str
    distance_cm: float | None
    date: str  # ISO 8601
    notes: str = ""

    @property
    def base(self) -> str:
        """'{keyer_id}_{session_id}_{condition}' (FormatError if a part is malformed)."""
        return make_base(self.keyer_id, self.session_id, self.condition)


@dataclass
class AudioCapture:
    samples: np.ndarray         # mono float32 at native_rate
    native_rate: int
    device_name: str
    first_sample_host_s: float  # host clock time of samples[0]
    time_source: str            # "adc" (PortAudio ADC time), "callback" (estimate) or "fake"
    n_overflows: int


class SerialSource(Protocol):
    name: str

    def start(self, builder: KeyLogBuilder, origin_s: float) -> None: ...
    def stop(self) -> None: ...


class AudioSource(Protocol):
    def start(self, origin_s: float) -> None: ...
    def stop(self) -> AudioCapture: ...


# ---------------------------------------------------------------- serial sources

class PortSerialSource:
    """Reads the ESP32 serial port in a background thread and feeds complete lines to a builder.

    The byte stream is split on '\\n' here (not with readline()), so a read
    timeout never cuts a line in two; each line is stamped when its last
    chunk arrived. `port` can be a pyserial URL such as "loop://" for tests.
    """

    def __init__(self, port: str, baud: int = SERIAL_BAUD, clock: Clock = time.perf_counter) -> None:
        self.name = port
        self._port, self._baud, self._clock = port, baud, clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.handle: Any = None

    def start(self, builder: KeyLogBuilder, origin_s: float) -> None:
        import serial  # pyserial

        handle = serial.serial_for_url(self._port, baudrate=self._baud, timeout=0.05,
                                       do_not_open=True)
        handle.dtr = False  # keep DTR/RTS low so the ESP32 is not reset (or put
        handle.rts = False  # into its bootloader) when the port opens
        handle.open()       # serial.SerialException (an OSError) if the port is missing or busy
        self.handle = handle
        self._thread = threading.Thread(target=self._run, args=(builder,), daemon=True)
        self._thread.start()

    def _run(self, builder: KeyLogBuilder) -> None:
        pending = b""
        while not self._stop.is_set():
            chunk = self.handle.read(max(1, self.handle.in_waiting))
            if not chunk:
                continue
            arrived = self._clock()
            pending += chunk
            *lines, pending = pending.split(b"\n")
            for line in lines:
                builder.feed(line.decode("ascii", errors="replace"), arrived)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.handle is not None:
            self.handle.close()


class FakeSerialSource:
    """Replays FakeKeying.serial_lines() in real time, as if they came from the ESP32."""

    name = "fake"

    def __init__(self, keying: FakeKeying, clock: Clock = time.perf_counter) -> None:
        self._keying, self._clock = keying, clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, builder: KeyLogBuilder, origin_s: float) -> None:
        self._thread = threading.Thread(target=self._run, args=(builder, origin_s), daemon=True)
        self._thread.start()

    def _run(self, builder: KeyLogBuilder, origin_s: float) -> None:
        for delay_s, line in self._keying.serial_lines():
            if self._stop.wait(max(0.0, origin_s + delay_s - self._clock())):
                return
            builder.feed(line, self._clock())

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


# ---------------------------------------------------------------- audio sources

class MicSource:
    """Records the microphone at its native rate; timestamps the first sample on the host clock.

    Preferred: PortAudio's ADC time of the first buffer (time_info), mapped to
    the host clock through the callback's currentTime. Fallback when the host
    API does not provide it: callback time minus buffer length and input latency.
    """

    def __init__(self, device: int | str | None = None, clock: Clock = time.perf_counter) -> None:
        import sounddevice as sd

        try:
            info = sd.query_devices(device, kind="input")
        except (ValueError, sd.PortAudioError) as exc:
            raise OSError(f"microphone {device!r}: {exc}") from exc
        self._sd, self._device, self._clock = sd, device, clock
        self.device_name = str(info["name"])
        self.native_rate = int(info["default_samplerate"])
        self._blocks: list[np.ndarray] = []
        self._first_host_s: float | None = None
        self._time_source = "callback"
        self._overflows = 0
        self._stream: Any = None

    def start(self, origin_s: float) -> None:
        try:
            self._stream = self._sd.InputStream(device=self._device, channels=1, dtype="float32",
                                                samplerate=self.native_rate, callback=self._callback)
            self._stream.start()
        except self._sd.PortAudioError as exc:
            raise OSError(f"microphone {self.device_name!r}: {exc}") from exc

    def _callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        now = self._clock()
        if self._first_host_s is None:
            adc, current = time_info.inputBufferAdcTime, time_info.currentTime
            if adc > 0 and 0 <= current - adc < 1.0:
                self._first_host_s, self._time_source = now - (current - adc), "adc"
            else:
                self._first_host_s = now - frames / self.native_rate - float(self._stream.latency)
        if status.input_overflow:
            self._overflows += 1
        self._blocks.append(indata[:, 0].copy())

    def stop(self) -> AudioCapture:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
        if not self._blocks or self._first_host_s is None:
            raise OSError(f"no audio was captured from {self.device_name!r}")
        return AudioCapture(np.concatenate(self._blocks), self.native_rate, self.device_name,
                            self._first_host_s, self._time_source, self._overflows)


class FakeMicSource:
    """Delivers FakeKeying.audio() in real time in 20 ms blocks, at a 48 kHz 'native' rate."""

    device_name = "fake microphone"

    def __init__(self, keying: FakeKeying, native_rate: int = 48_000, block: int = 960,
                 start_delay_s: float = 0.05, clock: Clock = time.perf_counter) -> None:
        self._keying, self.native_rate, self._block = keying, native_rate, block
        self._start_delay_s, self._clock = start_delay_s, clock
        self._blocks: list[np.ndarray] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._first_host_s = 0.0

    def start(self, origin_s: float) -> None:
        self._first_host_s = origin_s + self._start_delay_s
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        rng = np.random.default_rng(self._keying.seed + 1)
        k = 0
        while True:
            ready_at = self._first_host_s + (k + 1) * self._block / self.native_rate
            if self._stop.wait(max(0.0, ready_at - self._clock())):
                return
            n = np.arange(k * self._block, (k + 1) * self._block)
            self._blocks.append(self._keying.audio(self._start_delay_s + n / self.native_rate, rng))
            k += 1

    def stop(self) -> AudioCapture:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        samples = np.concatenate(self._blocks) if self._blocks else np.zeros(0, np.float32)
        return AudioCapture(samples, self.native_rate, self.device_name,
                            self._first_host_s, "fake", 0)


# ---------------------------------------------------------------- session

def to_8k(samples: np.ndarray, native_rate: int) -> np.ndarray:
    """Resample to 8 kHz with a zero-phase polyphase filter (sample 0 stays at time 0)."""
    if native_rate == SAMPLE_RATE:
        return samples.astype(np.float32)
    g = gcd(SAMPLE_RATE, native_rate)
    return resample_poly(samples, SAMPLE_RATE // g, native_rate // g).astype(np.float32)


def _wait(seconds: float, origin_s: float, clock: Clock, echo: Callable[[str], None]) -> None:
    """Sleep until origin + seconds, with a progress line every 30 s; Ctrl+C stops early."""
    next_report = 30.0
    try:
        while (elapsed := clock() - origin_s) < seconds:
            if elapsed >= next_report:
                echo(f"  recording... {elapsed:.0f}/{seconds:.0f} s")
                next_report += 30.0
            time.sleep(min(0.1, max(0.0, seconds - elapsed)))
    except KeyboardInterrupt:
        echo("  stopped early (Ctrl+C); saving what was recorded")


def build_meta(info: SessionInfo, capture: AudioCapture, builder: KeyLogBuilder,
               serial_name: str, duration_s: float) -> dict[str, Any]:
    """Session metadata: the contract's required keys plus the recorder's optional ones."""
    notes = info.notes
    if builder.clock_went_backwards:
        notes = (notes + " | " if notes else "") + "ESP32 clock went backwards (reset?) during recording"
    return {
        "keyer_id": info.keyer_id, "session_id": info.session_id, "condition": info.condition,
        "text_keyed": info.text_keyed, "mic": info.mic, "distance_cm": info.distance_cm,
        "date": info.date,
        "sample_rate": SAMPLE_RATE, "native_sample_rate": capture.native_rate,
        "input_device": capture.device_name, "serial_port": serial_name,
        "firmware_version": builder.firmware_version, "duration_s": round(duration_s, 3),
        **builder.counts(), "notes": notes,
        "audio_time_source": capture.time_source, "audio_overflows": capture.n_overflows,
    }


def format_summary(paths: SessionPaths, meta: dict[str, Any], builder: KeyLogBuilder) -> str:
    """Human-readable result of one recording, with warnings for anything suspicious."""
    lines = [
        f"Recorded {paths.base}: {meta['duration_s']:.1f} s of audio from {meta['input_device']!r} "
        f"({meta['native_sample_rate']} Hz -> {SAMPLE_RATE} Hz, first-sample time: {meta['audio_time_source']})",
        f"  key events: {meta['n_press'] + meta['n_release']} ({meta['n_press']} press, "
        f"{meta['n_release']} release) | heartbeats: {meta['n_heartbeat']} | "
        f"dropped lines: {meta['n_malformed_lines']} | lost events: {meta['n_lost_events']}",
        f"  firmware: {meta['firmware_version']} on {meta['serial_port']}",
        f"  wrote {paths.wav}, {paths.key_log.name}, {paths.meta.name}",
    ]
    if meta["n_heartbeat"] == 0:
        lines.append("  WARNING: no heartbeats: wrong port, or the keyer is not running the TIRESIAS firmware")
    if builder.clock_went_backwards:
        lines.append("  WARNING: the ESP32 clock went backwards (reset?): retake this session")
    if meta["n_lost_events"]:
        lines.append("  WARNING: the firmware lost key events: retake this session")
    if meta["audio_overflows"]:
        lines.append(f"  WARNING: {meta['audio_overflows']} audio input overflows (dropped audio)")
    return "\n".join(lines)


def record_session(info: SessionInfo, root: Path, seconds: float, serial_source: SerialSource,
                   audio_source: AudioSource, clock: Clock = time.perf_counter,
                   echo: Callable[[str], None] = print) -> tuple[SessionPaths, dict[str, Any]]:
    """Record for `seconds` (or until Ctrl+C), then write the session's three files.

    The serial source starts first so heartbeats from before the first audio
    sample are kept (negative t_laptop_ms). Never overwrites existing files.
    """
    paths = SessionPaths(Path(root), info.base)
    for path in (paths.wav, paths.key_log, paths.meta):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}; use a new --session for a retake")
    builder = KeyLogBuilder()
    origin_s = clock()
    serial_source.start(builder, origin_s)
    try:
        audio_source.start(origin_s)
        try:
            echo(f"Recording {info.base} for {seconds:g} s (Ctrl+C to stop early)...")
            _wait(seconds, origin_s, clock, echo)
        finally:
            capture = audio_source.stop()
    finally:
        serial_source.stop()

    audio = to_8k(capture.samples, capture.native_rate)
    paths.wav.parent.mkdir(parents=True, exist_ok=True)
    write_wav(paths.wav, audio)
    key_log = builder.to_frame(capture.first_sample_host_s)
    try:
        write_key_log(paths.key_log, key_log)
    except FormatError as exc:  # should not happen; never lose a session over it
        fallback = paths.key_log.with_name(f"{paths.base}.invalid.csv")
        key_log.to_csv(fallback, index=False)
        echo(f"  WARNING: key log failed validation ({exc}); raw rows saved to {fallback}")
    meta = build_meta(info, capture, builder, serial_source.name, len(audio) / SAMPLE_RATE)
    write_meta(paths.meta, meta)
    echo(format_summary(paths, meta, builder))
    return paths, meta


# ---------------------------------------------------------------- CLI

def list_input_devices() -> str:
    """One line per input device; '*' marks the default."""
    import sounddevice as sd

    default_input = sd.default.device[0]
    lines = []
    for index, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] > 0:
            host_api = sd.query_hostapis(device["hostapi"])["name"]
            mark = "*" if index == default_input else " "
            lines.append(f"{mark} {index:3d}  {device['name']}  ({host_api}, "
                         f"{device['max_input_channels']} ch, {device['default_samplerate']:.0f} Hz)")
    return "\n".join(lines)


def _device(value: str) -> int | str:
    return int(value) if value.isdigit() else value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m recorder.record",
                                description="Record mic audio + ESP32 key log for one session.")
    p.add_argument("--list-devices", action="store_true", help="list input devices and exit")
    p.add_argument("--keyer", help="anonymous keyer ID, e.g. K03")
    p.add_argument("--session", help="session ID, e.g. S01 (a retake gets a new one)")
    p.add_argument("--condition", help="quiet, talking, music or far")
    p.add_argument("--text", help="text the keyer is asked to send (text_keyed)")
    p.add_argument("--port", help="ESP32 serial port, e.g. COM5")
    p.add_argument("--seconds", type=float, default=600.0, help="recording length (default 600)")
    p.add_argument("--mic", default="laptop-internal", help="mic description for the metadata")
    p.add_argument("--distance-cm", type=float, help="buzzer-to-mic distance in cm")
    p.add_argument("--device", type=_device, help="input device index or name (see --list-devices); "
                                                  "a WASAPI device gives exact ADC timestamps")
    p.add_argument("--root", type=Path, default=Path("data"), help="data root; files go to ROOT/raw/")
    p.add_argument("--notes", default="", help="free-text notes for the metadata")
    p.add_argument("--fake-serial", metavar="TEXT", help="no ESP32: synthesize key events keying TEXT")
    p.add_argument("--fake-wpm", type=float, default=20.0, help="speed for --fake-serial (default 20)")
    p.add_argument("--fake-audio", action="store_true",
                   help="no microphone: synthesize the tone of the --fake-serial keying")
    p.add_argument("--seed", type=int, default=0, help="seed for the fake devices")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_devices:
        print(list_input_devices())
        return 0
    missing = [flag for flag, value in (("--keyer", args.keyer), ("--session", args.session),
                                        ("--condition", args.condition)) if value is None]
    if missing:
        parser.error(f"missing {', '.join(missing)}")
    fake = args.fake_serial is not None
    if args.fake_audio and not fake:
        parser.error("--fake-audio needs --fake-serial (the fake tone follows the fake keying)")
    if not fake:
        missing = [flag for flag, value in (("--port", args.port), ("--text", args.text),
                                            ("--distance-cm", args.distance_cm)) if value is None]
        if missing:
            parser.error(f"a real recording needs {', '.join(missing)} (or use --fake-serial)")
    try:
        text = normalize_text(args.fake_serial if fake else args.text)
        info = SessionInfo(
            keyer_id=args.keyer, session_id=args.session, condition=args.condition, text_keyed=text,
            mic="fake" if args.fake_audio else args.mic,
            distance_cm=args.distance_cm if args.distance_cm is not None else 0.0,
            date=datetime.now().astimezone().isoformat(timespec="seconds"), notes=args.notes)
        _ = info.base
        keying = (FakeKeying(text, wpm=args.fake_wpm, duration_s=args.seconds, seed=args.seed)
                  if fake else None)
    except (ValueError, FormatError) as exc:
        parser.error(str(exc))

    try:
        serial_source = FakeSerialSource(keying) if keying else PortSerialSource(args.port)
        audio_source = FakeMicSource(keying) if args.fake_audio else MicSource(args.device)
        record_session(info, args.root, args.seconds, serial_source, audio_source)
    except OSError as exc:  # missing/busy port or microphone, file already exists
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
