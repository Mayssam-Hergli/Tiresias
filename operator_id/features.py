"""Fist features.

Purpose: describe how someone keys (not what they key): speed, dot/dash ratio,
         gap ratios in dot units, jitter, speed drift, over a window of elements.
         Raw durations from the front end are first classified into elements
         with the same k-means as decoder B1.
Owner:   Mayssam (built by Youssef)

Inputs:  labels DataFrame (element, t_start_ms, t_end_ms), or durations
         [(is_on, duration_ms), ...] from dsp/durations.py.
Outputs: feature dict with names in FEATURE_NAMES (NaN when a window has no
         such element, e.g. no word gap: XGBoost handles missing values).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.morse import MARKS
from decoders.b1_adaptive import fit_gaps, fit_marks

FEATURE_NAMES: list[str] = [
    "wpm",
    "dash_dot_ratio",
    "gap_symbol_ratio",
    "gap_letter_ratio",
    "gap_word_ratio",
    "dot_jitter",
    "dash_jitter",
    "gap_jitter",
    "speed_drift",
]
MAX_WORD_GAP_UNITS = 15.0  # longer silences are pauses, not word gaps


def classify_durations(durations: list[tuple[bool, float]]) -> pd.DataFrame:
    """Front-end durations -> elements table like the labels (leading/trailing silence dropped)."""
    runs = list(durations)
    while runs and not runs[0][0]:
        runs.pop(0)
    while runs and not runs[-1][0]:
        runs.pop()
    if not runs:
        return pd.DataFrame({"element": [], "t_start_ms": [], "t_end_ms": []})
    marks = np.array([d for on, d in runs if on])
    gaps = np.array([d for on, d in runs if not on])
    threshold, centers = fit_marks(marks, float(np.median(marks)))
    if centers is not None:
        unit = float(centers[0])                         # dots and dashes both present
    elif np.any(marks < threshold):
        unit = float(np.median(marks[marks < threshold]))
    else:
        unit = float(np.median(marks)) / 3               # dashes only
    t1, t2, _ = fit_gaps(gaps, unit) if len(gaps) else (2 * unit, 5 * unit, None)
    elements, t = [], np.cumsum([0.0] + [d for _, d in runs])
    for on, d in runs:
        if on:
            elements.append("dot" if d < threshold else "dash")
        else:
            elements.append("gap_symbol" if d < t1 else "gap_letter" if d < t2 else "gap_word")
    return pd.DataFrame({"element": elements, "t_start_ms": t[:-1], "t_end_ms": t[1:]})


def _robust_jitter(x: np.ndarray) -> float:
    if len(x) < 4:
        return np.nan
    q25, q50, q75 = np.percentile(x, [25, 50, 75])
    return float((q75 - q25) / q50)


def extract_fist_features(elements: pd.DataFrame) -> dict[str, float]:
    """Fist features of one window of elements."""
    durations = (elements["t_end_ms"] - elements["t_start_ms"]).to_numpy()
    kind = elements["element"].to_numpy()
    dots, dashes = durations[kind == "dot"], durations[kind == "dash"]
    unit = float(np.median(dots)) if len(dots) else (float(np.median(dashes)) / 3 if len(dashes) else np.nan)

    def gap_ratio(name: str, limit: float = np.inf) -> float:
        gaps = durations[kind == name]
        gaps = gaps[gaps < limit * unit] if np.isfinite(limit) else gaps
        return float(np.median(gaps) / unit) if len(gaps) else np.nan

    drift = np.nan
    if len(dots) >= 8:
        times = elements["t_start_ms"].to_numpy()[kind == "dot"] / 60_000.0  # minutes
        if np.ptp(times) > 0:
            drift = float(np.polyfit(times, np.log(dots), 1)[0])
    return {
        "wpm": 1200.0 / unit if unit else np.nan,
        "dash_dot_ratio": float(np.median(dashes) / unit) if len(dashes) and unit else np.nan,
        "gap_symbol_ratio": gap_ratio("gap_symbol"),
        "gap_letter_ratio": gap_ratio("gap_letter"),
        "gap_word_ratio": gap_ratio("gap_word", MAX_WORD_GAP_UNITS),
        "dot_jitter": _robust_jitter(dots),
        "dash_jitter": _robust_jitter(dashes),
        "gap_jitter": _robust_jitter(durations[kind == "gap_symbol"]),
        "speed_drift": drift,
    }


def windowed_features(elements: pd.DataFrame, window_elements: int = 200,
                      hop_elements: int = 50) -> pd.DataFrame:
    """One feature row per sliding window (training samples / live updates).

    A recording shorter than one window gives a single row over all of it.
    """
    elements = elements.reset_index(drop=True)
    starts = range(0, max(len(elements) - window_elements, 0) + 1, hop_elements)
    rows = [extract_fist_features(elements.iloc[s:s + window_elements]) for s in starts]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)
