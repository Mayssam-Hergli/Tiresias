"""Synthetic audio for a simulated session: tone, room and channel impairments.

Purpose: render key-down intervals as a buzzer-like tone (sine or
         band-limited square, slow pitch drift, ~5 ms raised-cosine edges),
         then degrade it like a laptop mic recording: fading, room echo,
         an interfering Morse signal, clicks, babble and white/pink noise at
         an exact SNR (docs/data_format.md, "SNR definition").
Owner:   Youssef

Inputs:  labels DataFrame (element, t_start_ms, t_end_ms), sample counts,
         impairment strengths, np.random.Generator.
Outputs: mono float audio at 8 kHz (np.ndarray). Note: square-wave harmonics
         at or above 4 kHz would alias, so only odd harmonics below
         HARMONIC_LIMIT_HZ are summed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

from common.morse import MARKS

SAMPLE_RATE = 8_000
HARMONIC_LIMIT_HZ = 3_800.0  # stay clear of the 4 kHz Nyquist frequency
EDGE_MS = 5.0


def mark_mask(labels: pd.DataFrame, n_samples: int, fs: int = SAMPLE_RATE) -> np.ndarray:
    """True for the samples inside a labelled dot or dash: [t_start, t_end)."""
    mask = np.zeros(n_samples, dtype=bool)
    marks = labels[labels["element"].isin(MARKS)]
    for start_ms, end_ms in zip(marks["t_start_ms"], marks["t_end_ms"]):
        a = int(np.ceil(start_ms * fs / 1000.0))
        b = int(np.ceil(end_ms * fs / 1000.0))
        mask[max(a, 0):min(b, n_samples)] = True
    return mask


def keying_envelope(labels: pd.DataFrame, n_samples: int, fs: int = SAMPLE_RATE,
                    edge_ms: float = EDGE_MS) -> np.ndarray:
    """0..1 envelope: the mark gate smoothed by a raised-cosine (Hann) kernel.

    Each edge takes edge_ms and is centred on the label time (half amplitude
    exactly at t_start / t_end).
    """
    gate = mark_mask(labels, n_samples, fs).astype(np.float64)
    width = max(int(round(edge_ms * fs / 1000.0)), 1)
    kernel = np.hanning(width + 2)[1:-1]
    kernel /= kernel.sum()
    return np.clip(np.convolve(gate, kernel, mode="same"), 0.0, 1.0)


def tone_frequency(n_samples: int, f0_hz: float, drift_frac: float, rng: np.random.Generator,
                   fs: int = SAMPLE_RATE) -> np.ndarray:
    """Instantaneous frequency (Hz) per sample: f0 with a slow random-walk drift of at most drift_frac."""
    if drift_frac <= 0 or n_samples == 0:
        return np.full(n_samples, f0_hz)
    n_ctrl = max(int(n_samples / fs / 0.25), 2)  # one control point every 250 ms
    walk = np.cumsum(rng.normal(size=n_ctrl))
    walk -= walk.mean()
    walk /= max(np.abs(walk).max(), 1e-12)
    drift = np.interp(np.arange(n_samples), np.linspace(0, n_samples - 1, n_ctrl), walk)
    return f0_hz * (1.0 + drift_frac * drift)


def oscillator(freq_hz: np.ndarray, waveform: str, rng: np.random.Generator,
               fs: int = SAMPLE_RATE) -> np.ndarray:
    """Sine, or square made of odd harmonics below HARMONIC_LIMIT_HZ (no aliasing)."""
    phase = 2 * np.pi * np.cumsum(freq_hz) / fs + rng.uniform(0, 2 * np.pi)
    if waveform == "sine":
        return np.sin(phase)
    if waveform != "square":
        raise ValueError(f"waveform must be 'sine' or 'square', got {waveform!r}")
    f_max = float(np.max(freq_hz)) if len(freq_hz) else 1.0
    out = np.zeros_like(phase)
    k = 1
    while k * f_max < HARMONIC_LIMIT_HZ:
        out += np.sin(k * phase) / k
        k += 2
    return 4 / np.pi * out


def unit_power(x: np.ndarray) -> np.ndarray:
    power = float(np.mean(x ** 2)) if len(x) else 0.0
    return x / np.sqrt(power) if power > 0 else x


def white_noise(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(size=n_samples)


def pink_noise(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """1/f power spectrum (white noise shaped in the frequency domain), unit power."""
    spectrum = np.fft.rfft(rng.normal(size=n_samples))
    f = np.arange(len(spectrum), dtype=np.float64)
    f[0] = 1.0
    spectrum /= np.sqrt(f)
    spectrum[0] = 0.0
    return unit_power(np.fft.irfft(spectrum, n=n_samples))


def fading_gain(n_samples: int, depth_db: float, rate_hz: float, rng: np.random.Generator,
                fs: int = SAMPLE_RATE) -> np.ndarray:
    """Slow gain between -depth_db and 0 dB: two incommensurate sinusoids around rate_hz."""
    t = np.arange(n_samples) / fs
    s = (0.6 * np.sin(2 * np.pi * rate_hz * t + rng.uniform(0, 2 * np.pi))
         + 0.4 * np.sin(2 * np.pi * rate_hz * 1.618 * t + rng.uniform(0, 2 * np.pi)))
    return 10 ** (depth_db * (s - 1.0) / 2.0 / 20.0)


def room_impulse_response(rt60_s: float, drr_db: float, rng: np.random.Generator,
                          fs: int = SAMPLE_RATE) -> np.ndarray:
    """Direct path (1.0) + exponentially decaying noise tail (-60 dB at rt60_s),
    with tail energy 10^(-drr_db/10) relative to the direct path."""
    n = max(int(rt60_s * fs), 2)
    tail = rng.normal(size=n - 1) * np.exp(-6.908 * np.arange(1, n) / n)
    tail *= np.sqrt(10 ** (-drr_db / 10) / np.sum(tail ** 2))
    return np.concatenate([[1.0], tail])


def apply_room(x: np.ndarray, impulse_response: np.ndarray) -> np.ndarray:
    return fftconvolve(x, impulse_response)[: len(x)]


def clicks(n_samples: int, rate_hz: float, amplitude: float, rng: np.random.Generator,
           fs: int = SAMPLE_RATE) -> np.ndarray:
    """Poisson-timed impulsive clicks: random sign, 0.3-2 ms exponential decay, 0.5-1 x amplitude."""
    out = np.zeros(n_samples)
    for _ in range(rng.poisson(rate_hz * n_samples / fs)):
        tau = rng.uniform(0.0003, 0.002) * fs
        length = int(6 * tau) + 1
        start = int(rng.integers(0, max(n_samples - length, 1)))
        shape = np.exp(-np.arange(length) / tau) * rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0)
        out[start:start + length] += amplitude * shape[: n_samples - start]
    return out


def load_background(path: Path, n_samples: int, rng: np.random.Generator,
                    fs: int = SAMPLE_RATE) -> tuple[np.ndarray, float]:
    """A random n_samples stretch of a noise WAV (any rate, mixed to mono, looped if short).

    Returns (unit-power audio, start offset in s within the file).
    """
    info = sf.info(str(path))
    native_needed = int(np.ceil(n_samples * info.samplerate / fs)) + 1
    start = int(rng.integers(0, max(info.frames - native_needed, 0) + 1))
    data, rate = sf.read(str(path), start=start, frames=native_needed, dtype="float64", always_2d=True)
    mono = data.mean(axis=1)
    if rate != fs:
        from math import gcd
        g = gcd(fs, int(rate))
        mono = resample_poly(mono, fs // g, int(rate) // g)
    if len(mono) == 0:
        raise ValueError(f"noise file {path} is empty")
    reps = int(np.ceil(n_samples / len(mono)))
    return unit_power(np.tile(mono, reps)[:n_samples]), start / info.samplerate


def mean_power(x: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean power of x (over the samples where mask is True, if given)."""
    selected = x if mask is None else x[mask]
    return float(np.mean(selected ** 2)) if len(selected) else 0.0
