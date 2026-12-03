"""Automatic gain control.

Purpose: normalize the tone level so the envelope threshold works whether the
         buzzer is near or far from the mic, and through slow fading. Two
         rolling quantiles of the envelope: the noise floor (20th percentile of
         the last 3 s: at least ~45 % of frames are gaps) and the mark level
         (95th percentile of the last 1 s, short enough to follow fading).
         Output (x - floor) / (level - floor) * target is ~0 in gaps and
         ~target in marks. The level is kept >= min_ratio x floor, so a long
         silence (noise only) stays below the threshold instead of being
         stretched up to 1. min_ratio trades silence against weak tones,
         measured on 120 simulated sessions + 4 minutes of noise: 8 gave 3.8
         false marks per minute of silence, 10 gives none and loses some
         sessions at -5..0 dB SNR (62 % -> 46 % exact), 12 loses many more.
Owner:   Mayssam (built by Youssef)

Inputs:  per-frame tone magnitude (np.ndarray) at rate_hz frames per second.
Outputs: gain-normalized signal of the same shape. agc() is offline (centred
         windows); AGCStream is causal and keeps its windows between chunks.
"""
from __future__ import annotations

import bisect
from collections import deque

import numpy as np
import pandas as pd

FLOOR_WINDOW_MS, FLOOR_QUANTILE = 3000.0, 0.20
LEVEL_WINDOW_MS, LEVEL_QUANTILE = 1000.0, 0.95
MIN_RATIO = 10.0


def _normalize(x: np.ndarray, floor: np.ndarray, level: np.ndarray, target: float,
               min_ratio: float) -> np.ndarray:
    level = np.maximum(np.maximum(level, min_ratio * floor), floor + 1e-12)
    return (x - floor) / (level - floor) * target


def agc(x: np.ndarray, rate_hz: float, target: float = 1.0, min_ratio: float = MIN_RATIO,
        floor_window_ms: float = FLOOR_WINDOW_MS, level_window_ms: float = LEVEL_WINDOW_MS) -> np.ndarray:
    """Offline AGC with centred rolling quantiles."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return x
    series = pd.Series(x)
    floor_n = max(int(floor_window_ms * rate_hz / 1000), 1)
    level_n = max(int(level_window_ms * rate_hz / 1000), 1)
    floor = series.rolling(floor_n, center=True, min_periods=1).quantile(FLOOR_QUANTILE).to_numpy()
    level = series.rolling(level_n, center=True, min_periods=1).quantile(LEVEL_QUANTILE).to_numpy()
    return _normalize(x, floor, level, target, min_ratio)


class RollingQuantile:
    """Quantile of the last n values (sorted list + deque; O(n) insert, fine for n ~ 600)."""

    def __init__(self, n: int, q: float) -> None:
        self.n, self.q = n, q
        self._window: deque[float] = deque()
        self._sorted: list[float] = []

    def push(self, x: float) -> float:
        self._window.append(x)
        bisect.insort(self._sorted, x)
        if len(self._window) > self.n:
            old = self._window.popleft()
            del self._sorted[bisect.bisect_left(self._sorted, old)]
        return self._sorted[int(round(self.q * (len(self._sorted) - 1)))]


class AGCStream:
    """Causal AGC that keeps its rolling windows between chunks (for live/)."""

    def __init__(self, rate_hz: float, target: float = 1.0, min_ratio: float = MIN_RATIO,
                 floor_window_ms: float = FLOOR_WINDOW_MS, level_window_ms: float = LEVEL_WINDOW_MS) -> None:
        self.target, self.min_ratio = target, min_ratio
        self._floor = RollingQuantile(max(int(floor_window_ms * rate_hz / 1000), 1), FLOOR_QUANTILE)
        self._level = RollingQuantile(max(int(level_window_ms * rate_hz / 1000), 1), LEVEL_QUANTILE)

    def prime(self, values: np.ndarray) -> None:
        """Fill the rolling windows without output (a stream's first second, so the very
        first frames are not normalized against a floor estimated from a handful of frames)."""
        for x in np.asarray(values, dtype=np.float64):
            self._floor.push(float(x))
            self._level.push(float(x))

    def process(self, chunk: np.ndarray) -> np.ndarray:
        chunk = np.asarray(chunk, dtype=np.float64)
        floor = np.empty_like(chunk)
        level = np.empty_like(chunk)
        for i, x in enumerate(chunk):
            floor[i] = self._floor.push(float(x))
            level[i] = self._level.push(float(x))
        return _normalize(chunk, floor, level, self.target, self.min_ratio)
