"""Fake ESP32 keyer and fake microphone, for running the recorder without hardware.

Purpose: produce the serial lines the keyer firmware would send while keying a
         text at a given WPM (with a fake ESP32 clock offset and drift, serial
         latency, and one line of boot noise), and the matching microphone
         audio (tone delayed by an acoustic latency, plus noise). The recorder
         treats both exactly like the real devices, so its threads, clocks and
         files can be tested end to end. The known offset, drift and delay also
         give the alignment code a ground truth later.
Owner:   Youssef

Inputs:  text, speed (WPM), recording length, seed.
Outputs: (delivery time s since recording start, line) pairs; audio samples
         for given sample times.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.morse import MARKS, nominal_timing, normalize_text

BOOT_NOISE_LINE = "rst:0x1 (POWERON_RESET),boot:0x13 (SPI_FAST_FLASH_BOOT)"
FAKE_FIRMWARE_VERSION = "0.1.0-fake"


@dataclass(frozen=True)
class FakeKeying:
    """Zero-jitter keying of `text`, timed relative to the recording start."""

    text: str
    wpm: float = 20.0
    duration_s: float = 10.0
    lead_s: float = 0.5               # silence before the first mark
    tail_s: float = 1.0               # minimum silence after the last mark (contract)
    esp_boot_s: float = 12.345        # ESP32 uptime when the recording starts
    drift_ppm: float = 40.0           # ESP32 clock runs this much fast
    latency_s: tuple[float, float] = (0.001, 0.004)  # serial arrival delay range
    acoustic_delay_s: float = 0.030   # buzzer -> air -> mic -> ADC
    tone_hz: float = 700.0
    tone_amplitude: float = 0.3
    noise_rms: float = 0.01
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", normalize_text(self.text))
        if not self.text:
            raise ValueError("fake keying needs some text")
        needed = self.key_edges_s()[-1] + self.tail_s
        if needed > self.duration_s:
            raise ValueError(f"keying {self.text!r} at {self.wpm:g} WPM needs {needed:.1f} s; "
                             f"record for at least that long")

    def key_edges_s(self) -> np.ndarray:
        """Alternating press, release, press, ... times in s since the recording start."""
        marks = [(start, end) for element, start, end in
                 nominal_timing(self.text, self.wpm, start_ms=self.lead_s * 1000.0)
                 if element in MARKS]
        return np.array([t for pair in marks for t in pair]) / 1000.0

    def esp_us(self, t_s: float) -> int:
        """ESP32 clock reading (µs) at t_s seconds after the recording start."""
        return int(round((t_s + self.esp_boot_s) * (1.0 + self.drift_ppm * 1e-6) * 1e6))

    def serial_lines(self) -> list[tuple[float, str]]:
        """(delivery time s since start, line), sorted, as the firmware would send them."""
        rng = np.random.default_rng(self.seed)
        lines: list[tuple[float, str]] = [
            (0.010, BOOT_NOISE_LINE),
            (0.020, f"# TIRESIAS keyer {FAKE_FIRMWARE_VERSION}"),
        ]
        for t in np.arange(0.1, self.duration_s, 1.0):
            lines.append((t + rng.uniform(*self.latency_s), f"H,{self.esp_us(t)}"))
        for seq, t in enumerate(self.key_edges_s()):
            state = 1 - seq % 2
            lines.append((t + rng.uniform(*self.latency_s), f"E,{seq},{self.esp_us(t)},{state}"))
        lines = [(t, line) for t, line in lines if t <= self.duration_s]
        return sorted(lines, key=lambda pair: pair[0])

    def audio(self, t_s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Microphone samples at times t_s (s since recording start): gated tone + white noise."""
        edges = self.key_edges_s() + self.acoustic_delay_s
        key_down = np.searchsorted(edges, t_s, side="right") % 2 == 1
        tone = self.tone_amplitude * np.sin(2 * np.pi * self.tone_hz * t_s) * key_down
        return (tone + rng.normal(0.0, self.noise_rms, size=t_s.shape)).astype(np.float32)
