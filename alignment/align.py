"""Align the ESP32 key log to the audio and turn it into element labels.

Purpose: put every press/release on the audio timeline (sample index / 8 kHz)
         and label each element, so recordings label themselves.
         1. ESP32 clock -> laptop clock: line fit on heartbeats and key events,
            through the lowest-latency points (serial latency only delays).
         2. Laptop clock -> audio clock: the remaining lag (audio input latency,
            acoustic delay) AND its slow drift (sound-card crystal vs
            perf_counter, tens of ppm = tens of ms over 10 min) by
            cross-correlating the key signal with the tone envelope: coarse
            (5 ms frames, all 400-1200 Hz bins, picks the tone bin), then fine
            (1 ms heterodyne envelope) per 30 s window, then a line fit.
         3. Dots/dashes by 2-means on log durations; symbol/letter/word gaps by
            3-means, with text_keyed only as a hint to pick the two gap
            thresholds (it never changes marks, so real keying mistakes stay).
         The tone envelope is computed here on purpose, not with dsp/: labels
         must not depend on the front end they are used to evaluate.
Owner:   Youssef

Inputs:  {root}/raw/{base}.wav, {base}.csv (key log), {base}.json (metadata).
Outputs: {root}/aligned/{base}.csv (labels) and {base}.json (metadata +
         alignment: method, offset_ms, drift_ppm, lag_ms, lag_drift_ppm,
         residual_ms, quality figures). See docs/data_format.md.

CLI (from the repo root):
  python -m alignment.align K01_S01_quiet [K02_S01_quiet ...] [--root data]
  python -m alignment.align --all [--root data] [--force]
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import correlate, correlation_lags

from common.formats import (SAMPLE_RATE, FormatError, SessionPaths, read_key_log, read_meta,
                            read_wav, write_labels, write_meta)
from common.morse import elements_to_text, normalize_text
from eval.metrics import edit_distance

FRAME_LEN, FRAME_HOP, NFFT = 160, 40, 256       # contract framing: 20 ms window, 5 ms hop
FRAME_MS = 1000.0 * FRAME_HOP / SAMPLE_RATE     # 5 ms
FRAME_CENTRE_MS = 1000.0 * FRAME_LEN / 2 / SAMPLE_RATE  # frame i is centred at 5 i + 10 ms
TONE_BAND_HZ = (400.0, 1200.0)
FINE_DECIM = 8                                  # 8 kHz -> 1 kHz fine envelope (1 ms steps)
MAX_LAG_MS = 500.0                              # coarse search range (Windows input latency)
FINE_SEARCH_MS = 50.0                           # fine search around the coarse lag
WINDOW_MS, WINDOW_HOP_MS = 30_000.0, 15_000.0
MIN_WINDOW_CORR = 0.3
UNKNOWN_CHAR = "*"                              # a mark pattern that is not a character


class AlignmentError(RuntimeError):
    """The session cannot be aligned (no key events, no tone, ...)."""


# ---------------------------------------------------------------- 1. ESP32 clock -> laptop clock

@dataclass(frozen=True)
class ClockFit:
    """t_laptop_ms = offset_ms + (1 + drift_ppm * 1e-6) * t_esp_ms (lowest-latency line)."""

    offset_ms: float
    drift_ppm: float
    latency_spread_ms: float  # median residual above the line (typical extra serial delay)
    n_points: int


def fit_clock(key_log: pd.DataFrame, keep_fraction: float = 0.3, iterations: int = 4) -> ClockFit:
    """Fit the ESP32 -> laptop mapping on every row (heartbeats and key events).

    Least squares, then refit on the rows closest to (or below) the line, a few
    times: that converges to the low-latency envelope. The final intercept puts
    the 2nd-percentile residual at 0.
    """
    t_esp = key_log["t_esp_ms"].to_numpy(dtype=np.float64)
    t_lap = key_log["t_laptop_ms"].to_numpy(dtype=np.float64)
    if len(t_esp) == 0:
        raise AlignmentError("the key log is empty: nothing to align")
    centre = float(np.mean(t_esp))
    x = t_esp - centre
    if len(t_esp) < 3 or np.ptp(x) < 1.0:  # too little to fit a drift: offset only
        intercept = float(np.min(t_lap - x))
        return ClockFit(intercept - centre, 0.0, float(np.median(t_lap - x - intercept)), len(x))
    keep = np.ones(len(x), dtype=bool)
    for _ in range(iterations):
        slope, intercept = np.polyfit(x[keep], t_lap[keep], 1)
        residual = t_lap - (intercept + slope * x)
        cut = np.quantile(residual[keep], keep_fraction)
        new_keep = residual <= cut
        if new_keep.sum() < max(5, int(0.05 * len(x))):
            break
        keep = new_keep
    residual = t_lap - slope * x
    intercept = float(np.quantile(residual, 0.02))
    spread = float(np.median(residual - intercept))
    return ClockFit(intercept - slope * centre, (slope - 1.0) * 1e6, spread, len(x))


def esp_to_laptop(t_esp_ms: np.ndarray, clock: ClockFit) -> np.ndarray:
    return clock.offset_ms + (1.0 + clock.drift_ppm * 1e-6) * np.asarray(t_esp_ms, dtype=np.float64)


def events_to_intervals(key_log: pd.DataFrame, clock: ClockFit) -> np.ndarray:
    """Press/release rows -> (n, 2) key-down intervals on the laptop timeline (ms).

    A release before the first press and a press without a release are dropped.
    """
    keys = key_log[key_log["event"] != "heartbeat"]
    events = keys["event"].to_numpy()
    times = esp_to_laptop(keys["t_esp_ms"].to_numpy(), clock)
    start = 1 if len(events) and events[0] == "release" else 0
    events, times = events[start:], times[start:]
    n = len(events) // 2
    if n and not (np.all(events[0:2 * n:2] == "press") and np.all(events[1:2 * n:2] == "release")):
        raise AlignmentError("press and release do not alternate in the key log")
    return times[: 2 * n].reshape(n, 2)


# ---------------------------------------------------------------- 2. laptop clock -> audio clock

def inside(intervals: np.ndarray, t_ms: np.ndarray) -> np.ndarray:
    """1.0 where t_ms falls inside a (sorted, non-overlapping) interval, else 0.0."""
    edges = intervals.ravel()
    return (np.searchsorted(edges, t_ms, side="right") % 2 == 1).astype(np.float64)


def band_log_magnitudes(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(bin freqs, log |STFT| of shape (n_frames, n_bins)) for bins in TONE_BAND_HZ."""
    freqs = np.fft.rfftfreq(NFFT, 1.0 / SAMPLE_RATE)
    band = (freqs >= TONE_BAND_HZ[0]) & (freqs <= TONE_BAND_HZ[1])
    if len(audio) < FRAME_LEN:
        raise AlignmentError("the audio is shorter than one frame")
    frames = sliding_window_view(audio.astype(np.float32), FRAME_LEN)[::FRAME_HOP]
    window = np.hanning(FRAME_LEN).astype(np.float32)
    out = np.empty((len(frames), int(band.sum())), dtype=np.float32)
    for a in range(0, len(frames), 8192):
        spectrum = np.abs(np.fft.rfft(frames[a:a + 8192] * window, n=NFFT, axis=1))[:, band]
        out[a:a + 8192] = np.log(spectrum + 1e-6)
    return freqs[band], out


def coarse_lag(log_mag: np.ndarray, freqs: np.ndarray, intervals: np.ndarray,
               max_lag_ms: float = MAX_LAG_MS) -> tuple[float, float, float]:
    """(tone_hz, lag_ms, correlation): coarse lag and the tone frequency.

    The lag comes from the best key/log-envelope correlation over every band
    bin and lags up to +/- max_lag_ms (lag > 0: audio later than the key).
    The tone bin is NOT the best-correlated one: without noise, every bin's
    log magnitude (window leakage over digital silence) follows the keying.
    It is the bin with the most energy during key-down minus key-up at that
    lag; an interferer keyed independently cancels out of that difference.
    """
    frame_t = np.arange(len(log_mag)) * FRAME_MS + FRAME_CENTRE_MS
    key = inside(intervals, frame_t)
    if not 0 < key.sum() < len(key):
        raise AlignmentError("no key-down time (or no key-up time) inside the audio")
    key -= key.mean()
    lags = correlation_lags(len(log_mag), len(key))
    near = np.abs(lags) <= max_lag_ms / FRAME_MS
    best_corr = np.full(log_mag.shape[1], -np.inf)
    best_lag = np.zeros(log_mag.shape[1], dtype=int)
    for b in range(log_mag.shape[1]):
        env = log_mag[:, b] - log_mag[:, b].mean()
        norm = np.linalg.norm(env) * np.linalg.norm(key)
        if norm == 0:
            continue
        corr = correlate(env, key, method="fft")[near] / norm
        i = int(np.argmax(corr))
        best_corr[b], best_lag[b] = corr[i], lags[near][i]
    if not np.isfinite(best_corr).any():
        raise AlignmentError("the audio is silent in the 400-1200 Hz band")

    def contrast(lag_frames: int) -> np.ndarray:
        down = inside(intervals + lag_frames * FRAME_MS, frame_t) > 0
        power = np.exp(2.0 * log_mag)
        return power[down].mean(axis=0) - power[~down].mean(axis=0)

    b = int(np.argmax(contrast(int(best_lag[np.argmax(best_corr)]))))
    lag = int(best_lag[b]) if best_corr[b] >= MIN_WINDOW_CORR else int(best_lag[np.argmax(best_corr)])
    profile = contrast(lag)
    tone = float(freqs[b])
    if 0 < b < len(freqs) - 1:  # parabola through the energy of the 3 bins around the peak
        y0, y1, y2 = profile[b - 1], profile[b], profile[b + 1]
        denom = y0 - 2 * y1 + y2
        if denom < 0:
            tone += float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) * (freqs[1] - freqs[0])
    return tone, lag * FRAME_MS, float(best_corr[b])


def heterodyne_envelope(audio: np.ndarray, tone_hz: float, smooth_ms: float = 10.0) -> np.ndarray:
    """Magnitude envelope of the tone at 1 kHz: sample m is centred at m ms (audio timeline).

    Linear magnitude on purpose: a gated tone smoothed by a centred moving
    average crosses half height exactly at the gate edge, so onsets and
    offsets carry no bias even when echo smears the offsets (a log envelope
    exaggerates the faint leading edge in silence and pulls the lag early).
    Clipped at the 99.5th percentile so clicks cannot dominate.
    """
    n = np.arange(len(audio))
    baseband = audio.astype(np.float64) * np.exp(-2j * np.pi * tone_hz * n / SAMPLE_RATE)
    half = int(smooth_ms * SAMPLE_RATE / 1000 / 2)
    padded = np.concatenate([np.zeros(half + 1, complex), baseband, np.zeros(half, complex)])
    cs = np.cumsum(padded)
    centres = np.arange(0, len(audio), FINE_DECIM)
    magnitude = np.abs((cs[centres + 2 * half + 1] - cs[centres]) / (2 * half + 1))
    return np.minimum(magnitude, np.quantile(magnitude, 0.995))


@dataclass(frozen=True)
class WindowLag:
    t_ms: float      # window centre, laptop timeline
    lag_ms: float
    corr: float


def window_lags(envelope: np.ndarray, intervals: np.ndarray, coarse_ms: float,
                search_ms: float = FINE_SEARCH_MS) -> list[WindowLag]:
    """Fine lag (1 ms steps, parabolic sub-ms peak) in 30 s windows over the keyed span."""
    first, last = float(intervals[0, 0]) - 1000.0, float(intervals[-1, 1]) + 1000.0
    span = last - first
    if span <= WINDOW_MS * 1.5:
        windows = [(first, last)]
    else:
        starts = np.arange(first, last - WINDOW_MS / 2, WINDOW_HOP_MS)
        windows = [(a, min(a + WINDOW_MS, last)) for a in starts]
    c, s = int(round(coarse_ms)), int(round(search_ms))
    results = []
    for a, b in windows:
        a = max(int(a), s - c, 0)
        b = min(int(b), len(envelope) - c - s - 1)
        if b - a < 1000:
            continue
        key = inside(intervals, np.arange(a, b, dtype=np.float64))
        if key.sum() < 100:  # under 0.1 s of key-down time: nothing to lock on
            continue
        key -= key.mean()
        seg = envelope[a + c - s: b + c + s]
        corr = np.correlate(seg, key, mode="valid")
        j = int(np.argmax(corr))
        best = seg[j: j + len(key)]
        r = float(corr[j] / (np.linalg.norm(key) * np.linalg.norm(best - best.mean()) + 1e-12))
        delta = 0.0
        if 0 < j < len(corr) - 1:
            denom = corr[j - 1] - 2 * corr[j] + corr[j + 1]
            if denom < 0:
                delta = 0.5 * (corr[j - 1] - corr[j + 1]) / denom
        results.append(WindowLag((a + b) / 2.0, c - s + j + delta, r))
    return results


@dataclass(frozen=True)
class LagFit:
    """lag(t) = lag_ms + lag_drift_ppm * 1e-6 * t, t on the laptop timeline (ms)."""

    lag_ms: float
    lag_drift_ppm: float
    residual_ms: float
    n_windows: int


def fit_lag(windows: list[WindowLag]) -> LagFit:
    """Robust line through the window lags (constant lag with fewer than 3 good windows)."""
    good = [w for w in windows if w.corr >= MIN_WINDOW_CORR]
    if not good:
        raise AlignmentError("no window correlates with the key log: wrong file, or no tone")
    t = np.array([w.t_ms for w in good])
    lag = np.array([w.lag_ms for w in good])
    if len(good) < 3:
        value = float(np.median(lag))
        return LagFit(value, 0.0, float(np.max(np.abs(lag - value))), len(good))
    keep = np.ones(len(t), dtype=bool)
    for _ in range(3):
        slope, intercept = np.polyfit(t[keep], lag[keep], 1)
        residual = lag - (intercept + slope * t)
        mad = np.median(np.abs(residual[keep]))
        new_keep = np.abs(residual) <= max(3 * 1.4826 * mad, 2.0)
        if new_keep.sum() < 3 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    rms = float(np.sqrt(np.mean(residual[keep] ** 2)))
    return LagFit(float(intercept), float(slope * 1e6), rms, int(keep.sum()))


def laptop_to_audio(t_ms: np.ndarray, lag: LagFit) -> np.ndarray:
    return t_ms + lag.lag_ms + lag.lag_drift_ppm * 1e-6 * t_ms


# ---------------------------------------------------------------- 3. intervals -> labels

def kmeans_1d(x: np.ndarray, centres: np.ndarray, iterations: int = 30) -> np.ndarray:
    """Plain 1-D k-means from the given initial centres; returns sorted centres."""
    centres = np.sort(np.asarray(centres, dtype=np.float64))
    for _ in range(iterations):
        edges = (centres[1:] + centres[:-1]) / 2
        label = np.searchsorted(edges, x)
        new = np.array([x[label == k].mean() if np.any(label == k) else centres[k]
                        for k in range(len(centres))])
        if np.allclose(new, centres):
            break
        centres = np.sort(new)
    return centres


def classify_marks(durations: np.ndarray, gaps: np.ndarray) -> tuple[np.ndarray, float]:
    """(is_dash per mark, dot unit in ms) from a 2-means on log mark durations."""
    logd = np.log(durations)
    if len(durations) >= 2:
        c = kmeans_1d(logd, np.quantile(logd, [0.2, 0.8]))
        if c[1] - c[0] >= np.log(1.8):
            is_dash = logd > (c[0] + c[1]) / 2
            unit = float(np.exp(c[0]))
            return is_dash, unit
    # one class only: dashes if marks are much longer than the shortest gaps (~1 unit)
    short_gap = float(np.quantile(gaps, 0.2)) if len(gaps) else float(np.median(durations))
    all_dashes = np.median(durations) > 2.0 * short_gap
    unit = float(np.median(durations)) / (3.0 if all_dashes else 1.0)
    return np.full(len(durations), all_dashes), unit


def gap_thresholds_kmeans(gaps: np.ndarray, unit: float) -> tuple[float, float]:
    """Symbol/letter and letter/word gap thresholds (ms) from a 3-means on log gaps."""
    default = (2.0 * unit, 5.0 * unit)
    if len(gaps) < 3:
        return default
    c = kmeans_1d(np.log(gaps), np.log(unit * np.array([1.0, 3.0, 7.0])))
    if c[1] - c[0] < np.log(1.5) or c[2] - c[1] < np.log(1.5):
        return default
    return float(np.exp((c[0] + c[1]) / 2)), float(np.exp((c[1] + c[2]) / 2))


def build_elements(is_dash: np.ndarray, gaps: np.ndarray, t1: float, t2: float) -> list[str]:
    gap_names = np.where(gaps < t1, "gap_symbol", np.where(gaps < t2, "gap_letter", "gap_word"))
    elements = []
    for i, dash in enumerate(is_dash):
        if i:
            elements.append(str(gap_names[i - 1]))
        elements.append("dash" if dash else "dot")
    return elements


def choose_gap_thresholds(is_dash: np.ndarray, gaps: np.ndarray, unit: float,
                          text_keyed: str) -> tuple[float, float, int]:
    """Thresholds whose decoded text is closest to text_keyed (k-means ones win ties).

    Returns (t1_ms, t2_ms, edit distance); distance is -1 when there is no text.
    """
    t1_k, t2_k = gap_thresholds_kmeans(gaps, unit)
    target = normalize_text(text_keyed) if text_keyed else ""
    if not target or len(gaps) == 0:
        return t1_k, t2_k, -1
    candidates = [(t1_k, t2_k)] + [
        (a * unit, b * unit) for a in np.linspace(1.4, 4.0, 14) for b in np.linspace(3.5, 12.0, 18)
        if b > 1.2 * a]
    best = None
    for t1, t2 in candidates:
        text = elements_to_text(build_elements(is_dash, gaps, t1, t2), unknown=UNKNOWN_CHAR)
        distance = edit_distance(target, text)
        closeness = abs(np.log(t1 / t1_k)) + abs(np.log(t2 / t2_k))
        if best is None or (distance, closeness) < best[0]:
            best = ((distance, closeness), t1, t2)
    (distance, _), t1, t2 = best
    return t1, t2, int(distance)


def intervals_to_labels(marks: np.ndarray, duration_ms: float,
                        text_keyed: str = "") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Key-down intervals on the audio timeline -> contract labels + classification info."""
    valid = (marks[:, 0] >= 0) & (marks[:, 1] <= duration_ms) & (marks[:, 1] > marks[:, 0])
    dropped = int((~valid).sum())
    marks = marks[valid]
    if len(marks) == 0:
        raise AlignmentError("no complete key-down interval inside the audio")
    durations = marks[:, 1] - marks[:, 0]
    gaps = marks[1:, 0] - marks[:-1, 1]
    is_dash, unit = classify_marks(durations, gaps)
    t1, t2, distance = choose_gap_thresholds(is_dash, gaps, unit, text_keyed)
    elements = build_elements(is_dash, gaps, t1, t2)
    starts, ends = np.empty(len(elements)), np.empty(len(elements))
    starts[0::2], ends[0::2] = marks[:, 0], marks[:, 1]      # marks
    starts[1::2], ends[1::2] = marks[:-1, 1], marks[1:, 0]   # the gaps between them
    labels = pd.DataFrame({"element": pd.Series(elements, dtype=object),
                           "t_start_ms": starts, "t_end_ms": ends})
    text = elements_to_text(elements, unknown=UNKNOWN_CHAR)
    target = normalize_text(text_keyed) if text_keyed else ""
    info = {
        "unit_ms": unit, "wpm": 1200.0 / unit,
        "symbol_letter_threshold_units": t1 / unit, "letter_word_threshold_units": t2 / unit,
        "n_marks": int(len(marks)), "n_marks_dropped": dropped,
        "n_unknown_letters": text.count(UNKNOWN_CHAR),
        "text_decoded": text,
        "text_cer": (distance / len(target)) if target and distance >= 0 else None,
    }
    return labels, info


# ---------------------------------------------------------------- session

@dataclass
class AlignmentResult:
    base: str
    labels: pd.DataFrame
    alignment: dict[str, Any]


def align_arrays(audio: np.ndarray, key_log: pd.DataFrame, text_keyed: str = "") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Core of the alignment, on arrays (no files)."""
    clock = fit_clock(key_log)
    intervals = events_to_intervals(key_log, clock)
    if len(intervals) == 0:
        raise AlignmentError("the key log has no complete press/release pair")
    freqs, log_mag = band_log_magnitudes(audio)
    tone_hz, coarse_ms, coarse_corr = coarse_lag(log_mag, freqs, intervals)
    envelope = heterodyne_envelope(audio, tone_hz)
    lag = fit_lag(window_lags(envelope, intervals, coarse_ms))
    marks = laptop_to_audio(intervals, lag)
    labels, info = intervals_to_labels(marks, len(audio) / SAMPLE_RATE * 1000.0, text_keyed)
    alignment = {
        "method": "xcorr",
        "offset_ms": clock.offset_ms, "drift_ppm": clock.drift_ppm,
        "lag_ms": lag.lag_ms, "lag_drift_ppm": lag.lag_drift_ppm, "residual_ms": lag.residual_ms,
        "n_windows": lag.n_windows, "coarse_corr": coarse_corr, "tone_hz": tone_hz,
        "serial_latency_spread_ms": clock.latency_spread_ms,
    } | info
    return labels, alignment


def align_session(base: str, root: Path = Path("data")) -> AlignmentResult:
    """Align {root}/raw/{base}.* and write {root}/aligned/{base}.csv / .json."""
    paths = SessionPaths(Path(root), base)
    audio, _ = read_wav(paths.wav)
    key_log = read_key_log(paths.key_log)
    meta = read_meta(paths.meta)
    labels, alignment = align_arrays(audio, key_log, meta.get("text_keyed", ""))
    paths.labels.parent.mkdir(parents=True, exist_ok=True)
    write_labels(paths.labels, labels)
    write_meta(paths.aligned_meta, meta | {"alignment": alignment})
    return AlignmentResult(base, labels, alignment)


def quality_warnings(alignment: dict[str, Any]) -> list[str]:
    """Things a human should look at before trusting the labels."""
    warnings = []
    if alignment["coarse_corr"] < 0.5:
        warnings.append(f"weak tone/key correlation {alignment['coarse_corr']:.2f}")
    if alignment["residual_ms"] > 3.0:
        warnings.append(f"lag residual {alignment['residual_ms']:.1f} ms")
    if abs(alignment["lag_drift_ppm"]) > 300:
        warnings.append(f"implausible audio clock drift {alignment['lag_drift_ppm']:.0f} ppm")
    if alignment["text_cer"] is not None and alignment["text_cer"] > 0.1:
        warnings.append(f"keyed text differs from text_keyed (CER {alignment['text_cer']:.0%})")
    if alignment["n_unknown_letters"]:
        warnings.append(f"{alignment['n_unknown_letters']} mark patterns are not characters")
    return warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m alignment.align",
                                     description="Align key logs to audio and write labels.")
    parser.add_argument("bases", nargs="*", help="session names, e.g. K01_S01_quiet")
    parser.add_argument("--all", action="store_true", help="every session in ROOT/raw/")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--force", action="store_true",
                        help="also re-align sessions whose labels are exact (simulated)")
    args = parser.parse_args(argv)
    bases = sorted(p.stem for p in (args.root / "raw").glob("*.wav")) if args.all else args.bases
    if not bases:
        parser.error("give session names or --all")
    failures = 0
    for base in bases:
        paths = SessionPaths(args.root, base)
        try:
            if paths.aligned_meta.exists() and not args.force:
                existing = read_meta(paths.aligned_meta).get("alignment", {})
                if existing.get("method") == "exact":
                    print(f"{base}: exact labels already there (simulated), skipped; --force to redo")
                    continue
            result = align_session(base, args.root)
        except (AlignmentError, FormatError, OSError) as exc:
            print(f"{base}: FAILED: {exc}", file=sys.stderr)
            failures += 1
            continue
        a = result.alignment
        cer_text = "n/a" if a["text_cer"] is None else f"{a['text_cer']:.1%}"
        print(f"{base}: {a['n_marks']} marks, {a['wpm']:.1f} WPM, tone {a['tone_hz']:.0f} Hz, "
              f"lag {a['lag_ms']:.1f} ms ({a['lag_drift_ppm']:+.0f} ppm, residual "
              f"{a['residual_ms']:.1f} ms), ESP32 drift {a['drift_ppm']:+.1f} ppm, "
              f"corr {a['coarse_corr']:.2f}, text CER {cer_text}")
        for warning in quality_warnings(a):
            print(f"  WARNING: {warning}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
