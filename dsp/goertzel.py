"""Goertzel tone tracking.

Purpose: measure the keying tone frame by frame, and find the actual tone
         frequency (the buzzer may sit off 700 Hz; simulated tones are 500-1000 Hz).
Owner:   Mayssam (built by Youssef)

Inputs:  mono float audio (np.ndarray, 8 kHz), target or search frequency range.
         Framing (contract): 20 ms Hann window (160 samples), 5 ms hop (40
         samples); frame i covers samples [40 i, 40 i + 160), centred at 5 i + 10 ms.
Outputs: per-frame tone magnitude (np.ndarray, 200 frames/s, in units of sine
         amplitude), estimated tone frequency (Hz).
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SAMPLE_RATE = 8_000
DEFAULT_TONE_HZ = 700.0
FRAME_LEN = 160  # 20 ms
HOP = 40         # 5 ms
TONE_SEARCH_HZ = (400.0, 1200.0)  # contract: the tone can be anywhere in this band
WINDOW = np.hanning(FRAME_LEN)


def goertzel_power(frame: np.ndarray, freq_hz: float, sample_rate: int = SAMPLE_RATE) -> float:
    """Power of one frequency in one frame: the classic Goertzel recursion (no window).

    Equal to |sum_n frame[n] exp(-j 2 pi f n / fs)|^2. goertzel_frames computes the
    same quantity on Hann-windowed frames, vectorized.
    """
    coeff = 2.0 * np.cos(2.0 * np.pi * freq_hz / sample_rate)
    s1 = s2 = 0.0
    for x in np.asarray(frame, dtype=np.float64):
        s1, s2 = x + coeff * s1 - s2, s1
    return float(s1 * s1 + s2 * s2 - coeff * s1 * s2)


def frame_signal(audio: np.ndarray, frame_len: int = FRAME_LEN, hop: int = HOP) -> np.ndarray:
    """(n_frames, frame_len) view of the audio, n_frames = 1 + (N - frame_len) // hop (contract)."""
    audio = np.asarray(audio, dtype=np.float64)
    if len(audio) < frame_len:
        return np.zeros((0, frame_len))
    return sliding_window_view(audio, frame_len)[::hop]


def _kernels(freqs_hz: np.ndarray, frame_len: int, sample_rate: int) -> np.ndarray:
    """(frame_len, n_freqs) Hann-windowed complex exponentials, scaled so a sine of
    amplitude A gives magnitude A."""
    n = np.arange(frame_len)[:, None]
    window = np.hanning(frame_len)[:, None]
    return window * np.exp(-2j * np.pi * np.asarray(freqs_hz)[None, :] * n / sample_rate) * (2.0 / window.sum())


def goertzel_frames(audio: np.ndarray, freq_hz: float, frame_len: int = FRAME_LEN, hop: int = HOP,
                    sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Tone magnitude for every frame (Hann window): a sine of amplitude A at freq_hz gives A."""
    frames = frame_signal(audio, frame_len, hop)
    return np.abs(frames @ _kernels(np.array([freq_hz]), frame_len, sample_rate))[:, 0]


CLICK_OFFSETS_HZ = (-450.0, -300.0, 300.0, 450.0)


def broadband_frames(audio: np.ndarray, tone_hz: float, frame_len: int = FRAME_LEN, hop: int = HOP,
                     sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Mean magnitude at four off-tone frequencies (tone +/- 300 and 450 Hz) per frame.

    Far outside the Hann main lobe (+/- 100 Hz), so the tone leaves them alone;
    a click or any other broadband burst lights them up together with the tone bin.
    """
    freqs = np.clip(tone_hz + np.array(CLICK_OFFSETS_HZ), 100.0, sample_rate / 2 - 100.0)
    frames = frame_signal(audio, frame_len, hop)
    return np.abs(frames @ _kernels(freqs, frame_len, sample_rate)).mean(axis=1)


def suppress_clicks(magnitude: np.ndarray, broadband: np.ndarray, baseline: np.ndarray,
                    factor: float = 4.0, last_clean: float | None = None) -> tuple[np.ndarray, float | None]:
    """Hold the tone magnitude through broadband bursts (clicks).

    A frame is a click if the off-tone magnitude is factor x above its own
    baseline (rolling median) and at least 0.3 x the tone magnitude; its tone
    magnitude is replaced by the last clean value. Returns (cleaned, last clean
    value) so streaming can carry it over to the next chunk.
    """
    out = np.asarray(magnitude, dtype=np.float64).copy()
    click = (broadband > factor * np.maximum(baseline, 1e-12)) & (broadband > 0.3 * out)
    for i in range(len(out)):
        if click[i]:
            if last_clean is not None:
                out[i] = last_clean
        else:
            last_clean = out[i]
    return out, last_clean


def tone_scores(audio: np.ndarray, freqs_hz: np.ndarray, frame_len: int = FRAME_LEN,
                hop: int = 2 * HOP, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """How strongly each candidate frequency carries a keyed (on/off) tone.

    Score = (p90 - p20 of the frame power) / that bin's floor. Dividing by the
    floor makes stationary noise of any colour score the same everywhere; the
    floor is kept above 1e-4 of the strongest bin, so that in a noise-free file
    the window leakage around the tone (which is also keyed) cannot compete.
    """
    frames = frame_signal(audio, frame_len, hop)
    if len(frames) == 0:
        return np.zeros(len(freqs_hz))
    power = np.abs(frames @ _kernels(freqs_hz, frame_len, sample_rate)) ** 2
    p90, p20 = np.percentile(power, [90, 20], axis=0)
    floor = np.maximum(p20, 1e-4 * p90.max() + 1e-20)
    return (p90 - p20) / floor


def track_tone(audio: np.ndarray, f_min: float = TONE_SEARCH_HZ[0], f_max: float = TONE_SEARCH_HZ[1],
               step_hz: float = 10.0, sample_rate: int = SAMPLE_RATE) -> float:
    """Scan Goertzel bins over [f_min, f_max]; return the strongest keyed tone (Hz).

    Parabolic interpolation between grid points; DEFAULT_TONE_HZ for silent audio.
    """
    freqs = np.arange(f_min, f_max + step_hz / 2, step_hz)
    scores = tone_scores(audio, freqs, sample_rate=sample_rate)
    if not np.any(scores > 0):
        return DEFAULT_TONE_HZ
    k = int(np.argmax(scores))
    if 0 < k < len(freqs) - 1:
        y0, y1, y2 = scores[k - 1], scores[k], scores[k + 1]
        denom = y0 - 2 * y1 + y2
        if denom < 0:
            return float(freqs[k] + np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5) * step_hz)
    return float(freqs[k])
