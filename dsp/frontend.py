"""DSP front end: tone tracking -> Goertzel envelope -> AGC -> durations, plus STFT.

Purpose: one entry point from raw audio to durations and spectrogram, offline
         (run_frontend) and streaming (StreamingFrontend), with the contract
         framing (20 ms Hann, 5 ms hop, frame i centred at 5 i + 10 ms).
Owner:   Mayssam (built by Youssef)

Inputs:  mono float audio at 8 kHz (whole file or live chunks), FrontendConfig.
Outputs: FrontendOutput: tracked tone (Hz), normalized envelope (~0 gap, ~1 mark)
         and its frame rate, durations [(is_on, duration_ms), ...], and the
         contract STFT (129 bins x frames, dB) for the dashboard and M2.
         Streaming: only what is new since the previous call; an ongoing
         silence is emitted once it is clearly longer than a word gap, so
         decoders can finish the last word without waiting for the next key.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from dsp.agc import AGCStream, RollingQuantile, agc
from dsp.durations import FRAME_CENTRE_MS, crossing_ms, durations_from_envelope
from dsp.goertzel import (CLICK_OFFSETS_HZ, DEFAULT_TONE_HZ, FRAME_LEN, HOP, _kernels, broadband_frames,
                          frame_signal, goertzel_frames, suppress_clicks, tone_scores, track_tone)

SAMPLE_RATE = 8_000
NFFT = 256
WINDOW = np.hanning(FRAME_LEN)
CLICK_BASELINE_FRAMES = 200  # 1 s rolling median of the off-tone magnitude


@dataclass
class FrontendConfig:
    sample_rate: int = SAMPLE_RATE
    window_ms: float = 20.0          # 160 samples at 8 kHz (contract)
    hop_ms: float = 5.0              # 40 samples at 8 kHz -> 200 frames/s (contract)
    tone_search_hz: tuple[float, float] = (400.0, 1200.0)  # contract
    tone_hz: float | None = None     # fixed tone: skip tracking
    bandwidth_hz: float = 100.0      # for dsp.bandpass users (dashboard audio)
    smoothing_ms: float = 0.0        # the 20 ms Hann frame already smooths
    min_run_ms: float = 10.0
    threshold_on: float = 0.55
    threshold_off: float = 0.45
    retrack_every_s: float = 1.0     # streaming: re-check the tone this often...
    retrack_window_s: float = 4.0    # ...on this much recent audio
    flush_word_gaps: float = 1.3     # streaming: emit a silence this many word gaps long
    flush_default_ms: float = 1500.0  # ...before any speed estimate exists
    startup_s: float = 1.0           # streaming: buffer this much, track the tone and prime the AGC on it


@dataclass
class FrontendOutput:
    tone_hz: float
    envelope: np.ndarray
    frame_rate_hz: float
    durations: list[tuple[bool, float]] = field(default_factory=list)
    spectrogram: np.ndarray | None = None  # (129, frames), 20 log10(|X| + 1e-6)


def stft(audio: np.ndarray, window_ms: float = 20.0, hop_ms: float = 5.0,
         sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Contract STFT: Hann 160, hop 40, FFT 256, 20 log10(|X| + 1e-6), shape (129, n_frames)."""
    frame_len = int(round(window_ms * sample_rate / 1000))
    hop = int(round(hop_ms * sample_rate / 1000))
    frames = frame_signal(audio, frame_len, hop)
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(frame_len), n=NFFT, axis=1))
    return (20.0 * np.log10(spectrum + 1e-6)).T


def run_frontend(audio: np.ndarray, config: FrontendConfig | None = None,
                 with_spectrogram: bool = True) -> FrontendOutput:
    """Offline: process a whole recording."""
    config = config or FrontendConfig()
    audio = np.asarray(audio, dtype=np.float64)
    tone = config.tone_hz or track_tone(audio, *config.tone_search_hz, sample_rate=config.sample_rate)
    frame_rate = 1000.0 / config.hop_ms
    magnitude = goertzel_frames(audio, tone, FRAME_LEN, HOP, config.sample_rate)
    broadband = broadband_frames(audio, tone, FRAME_LEN, HOP, config.sample_rate)
    baseline = pd.Series(broadband).rolling(CLICK_BASELINE_FRAMES, center=True, min_periods=1).median()
    magnitude, _ = suppress_clicks(magnitude, broadband, baseline.to_numpy())
    if config.smoothing_ms > 0:
        width = int(round(config.smoothing_ms / config.hop_ms))
        if width > 1 and len(magnitude) >= width:
            magnitude = np.convolve(magnitude, np.ones(width) / width, mode="same")
    env = agc(magnitude, frame_rate)
    total_ms = len(audio) / config.sample_rate * 1000.0
    runs = durations_from_envelope(env, frame_rate, total_ms, config.threshold_on,
                                   config.threshold_off, config.min_run_ms)
    return FrontendOutput(tone, env, frame_rate, runs, stft(audio) if with_spectrogram else None)


class StreamingFrontend:
    """Live: feed audio chunks of any size, get new envelope/STFT frames and completed durations.

    A completed run is held back until the next run is at least min_run_ms
    long, so a glitch can still be merged away (<= 10 ms extra delay).
    """

    def __init__(self, config: FrontendConfig | None = None) -> None:
        self.config = config or FrontendConfig()
        self.tone_hz = self.config.tone_hz or DEFAULT_TONE_HZ
        self.frame_rate = 1000.0 / self.config.hop_ms
        self._hop_ms = self.config.hop_ms
        self._kernel = self._tone_kernels(self.tone_hz)
        self._agc = AGCStream(self.frame_rate)
        self._click_baseline = RollingQuantile(CLICK_BASELINE_FRAMES, 0.5)
        self._last_clean: float | None = None
        self._startup: list[np.ndarray] = []
        self._started = self.config.startup_s <= 0
        self._buffer = np.zeros(0)
        history = int(self.config.retrack_window_s * self.config.sample_rate)
        self._history: deque[np.ndarray] = deque()
        self._history_len, self._history_max = 0, history
        self._since_retrack = 0
        self._frame = 0                       # index of the next frame
        self._env_tail: list[float] = []      # last envelope values, for edge interpolation
        self._on = False
        self._run_start = 0.0
        # last completed run, held back: (is_on, start_ms, duration_ms, already_emitted)
        self._pending: tuple[bool, float, float, bool] | None = None
        self._flushed = False
        self._marks: deque[float] = deque(maxlen=30)

    # ---------------------------------------------------------------- tone

    def _tone_kernels(self, tone_hz: float) -> np.ndarray:
        """Column 0: the tone; columns 1-4: the off-tone bins used to spot clicks."""
        freqs = np.concatenate([[tone_hz], np.clip(tone_hz + np.array(CLICK_OFFSETS_HZ), 100.0,
                                                    self.config.sample_rate / 2 - 100.0)])
        return _kernels(freqs, FRAME_LEN, self.config.sample_rate)

    def _remember(self, chunk: np.ndarray) -> None:
        self._history.append(chunk)
        self._history_len += len(chunk)
        while self._history and self._history_len - len(self._history[0]) >= self._history_max:
            self._history_len -= len(self._history.popleft())

    def _maybe_retrack(self, n_new: int) -> None:
        if self.config.tone_hz is not None:
            return
        self._since_retrack += n_new
        if self._since_retrack < self.config.retrack_every_s * self.config.sample_rate:
            return
        self._since_retrack = 0
        recent = np.concatenate(list(self._history))
        candidate = track_tone(recent, *self.config.tone_search_hz, sample_rate=self.config.sample_rate)
        if abs(candidate - self.tone_hz) < 15.0:
            return
        new, old = tone_scores(recent, np.array([candidate, self.tone_hz]), sample_rate=self.config.sample_rate)
        if new > 1.5 * old:  # switch only to a clearly stronger keyed tone
            self.tone_hz = candidate
            self._kernel = self._tone_kernels(candidate)

    # ---------------------------------------------------------------- durations

    def _flush_ms(self) -> float:
        if len(self._marks) < 4:
            return self.config.flush_default_ms
        dot = float(np.percentile(self._marks, 25))
        return float(np.clip(self.config.flush_word_gaps * 7 * dot, 250.0, 3000.0))

    def _release_pending(self, out: list[tuple[bool, float]]) -> None:
        if self._pending is not None:
            on, _, duration, emitted = self._pending
            if not emitted:
                out.append((on, duration))
            self._pending = None

    def _complete(self, end_ms: float, out: list[tuple[bool, float]]) -> None:
        """The current run ends at end_ms (a state change)."""
        duration = end_ms - self._run_start
        if duration < self.config.min_run_ms and self._pending is not None:
            # glitch: undo it, the previous run simply continues
            self._on, self._run_start, _, self._flushed = self._pending
            if self._on and self._marks:
                self._marks.pop()  # it will be counted again, longer, when it really ends
            self._pending = None
            return
        self._release_pending(out)
        if self._on:
            self._marks.append(duration)
        self._pending = (self._on, self._run_start, duration, (not self._on) and self._flushed)
        self._flushed = False
        self._on = not self._on
        self._run_start = end_ms

    def _step(self, x: float, out: list[tuple[bool, float]]) -> None:
        i = self._frame
        self._env_tail = (self._env_tail + [x])[-4:]
        turn_on = (not self._on) and x > self.config.threshold_on
        turn_off = self._on and x < self.config.threshold_off
        if turn_on or turn_off:
            tail = np.array(self._env_tail)
            edge = crossing_ms(tail, len(tail) - 1, turn_on, self._hop_ms, first_frame=i - len(tail) + 1)
            self._complete(max(edge, self._run_start + 0.01), out)
        now = FRAME_CENTRE_MS + i * self._hop_ms
        ongoing = now - self._run_start
        if self._pending is not None and ongoing >= self.config.min_run_ms:
            self._release_pending(out)
        if not self._on and not self._flushed and ongoing >= self._flush_ms():
            self._release_pending(out)
            out.append((False, ongoing))  # the silence is long enough to end a word
            self._flushed = True
        self._frame += 1

    # ---------------------------------------------------------------- public

    def _start(self, audio: np.ndarray) -> None:
        """First second: find the tone and prime the AGC on it, then it is processed normally.

        Without this the stream measured the default 700 Hz until the first re-track
        and normalized its first frames against a floor from a handful of frames,
        which produced false marks and a garbled first word.
        """
        if self.config.tone_hz is None:
            self.tone_hz = track_tone(audio, *self.config.tone_search_hz, sample_rate=self.config.sample_rate)
            self._kernel = self._tone_kernels(self.tone_hz)
        frames = frame_signal(audio, FRAME_LEN, HOP)
        if len(frames):
            self._agc.prime(np.abs(frames @ self._kernel)[:, 0])
        self._started = True

    def process(self, chunk: np.ndarray) -> FrontendOutput:
        chunk = np.asarray(chunk, dtype=np.float64)
        if not self._started:
            self._startup.append(chunk)
            if sum(len(c) for c in self._startup) < self.config.startup_s * self.config.sample_rate:
                return FrontendOutput(self.tone_hz, np.zeros(0), self.frame_rate, [], np.zeros((NFFT // 2 + 1, 0)))
            chunk = np.concatenate(self._startup)
            self._startup = []
            self._start(chunk)
        self._remember(chunk)
        self._buffer = np.concatenate([self._buffer, chunk])
        n_frames = 1 + (len(self._buffer) - FRAME_LEN) // HOP if len(self._buffer) >= FRAME_LEN else 0
        frames = frame_signal(self._buffer, FRAME_LEN, HOP)[:n_frames]
        self._buffer = self._buffer[n_frames * HOP:]
        self._maybe_retrack(len(chunk))
        bins = np.abs(frames @ self._kernel) if n_frames else np.zeros((0, 5))
        broadband = bins[:, 1:].mean(axis=1)
        baseline = np.array([self._click_baseline.push(float(b)) for b in broadband])
        magnitude, self._last_clean = suppress_clicks(bins[:, 0], broadband, baseline,
                                                      last_clean=self._last_clean)
        env = self._agc.process(magnitude)
        runs: list[tuple[bool, float]] = []
        for x in env:
            self._step(float(x), runs)
        spectrum = np.abs(np.fft.rfft(frames * WINDOW, n=NFFT, axis=1)) if n_frames else np.zeros((0, NFFT // 2 + 1))
        return FrontendOutput(self.tone_hz, env, self.frame_rate, [(bool(a), float(b)) for a, b in runs],
                              (20.0 * np.log10(spectrum + 1e-6)).T)
