"""Key-state durations.

Purpose: binarize the normalized envelope (with hysteresis) and convert it into
         a sequence of on/off run lengths in ms. Edge times are interpolated to
         where the envelope crosses half height (the true edge for a symmetric
         window), so durations are not quantized to the 5 ms frame step. This
         is what B0, B1, M1 and operator_id use.
Owner:   Mayssam (built by Youssef)

Inputs:  normalized envelope (np.ndarray, ~0 in gaps, ~1 in marks) at
         frame_rate_hz, frame i centred at 5 i + 10 ms (contract framing).
Outputs: list of (is_on: bool, duration_ms: float) in time order, alternating.
"""
from __future__ import annotations

import numpy as np

FRAME_CENTRE_MS = 10.0  # frame i is centred at 10 + i * hop_ms
EDGE_LEVEL = 0.5


def to_key_states(env: np.ndarray, threshold_on: float = 0.55, threshold_off: float = 0.45,
                  initial: bool = False) -> np.ndarray:
    """Hysteresis threshold -> boolean key state per frame."""
    states = np.empty(len(env), dtype=bool)
    on = initial
    for i, x in enumerate(env):
        on = (x >= threshold_off) if on else (x > threshold_on)
        states[i] = on
    return states


def run_lengths(states: np.ndarray, frame_rate_hz: float) -> list[tuple[bool, float]]:
    """Boolean frames -> [(is_on, duration_ms), ...], quantized to whole frames."""
    if len(states) == 0:
        return []
    change = np.flatnonzero(states[1:] != states[:-1]) + 1
    bounds = np.concatenate([[0], change, [len(states)]])
    hop_ms = 1000.0 / frame_rate_hz
    return [(bool(states[a]), float((b - a) * hop_ms)) for a, b in zip(bounds[:-1], bounds[1:])]


def crossing_ms(env: np.ndarray, i: int, rising: bool, hop_ms: float, first_frame: int = 0,
                level: float = EDGE_LEVEL) -> float:
    """Time (ms) where env crosses `level` just before frame i (state change at frame i).

    Linear interpolation between the two frames around the crossing, searched up
    to 3 frames back; falls back to half a hop before frame i.
    """
    for j in range(i, max(i - 3, 0), -1):
        a, b = env[j - 1], env[j]
        if (a < level <= b) if rising else (a > level >= b):
            frac = (level - a) / (b - a)
            return FRAME_CENTRE_MS + (first_frame + j - 1 + frac) * hop_ms
    return FRAME_CENTRE_MS + (first_frame + i - 0.5) * hop_ms


def remove_glitches(runs: list[tuple[bool, float]], min_ms: float = 10.0) -> list[tuple[bool, float]]:
    """Merge runs shorter than min_ms into their neighbours, shortest first.

    A short mark inside a gap (noise spike) disappears into one longer gap; a
    short gap inside a mark (dropout) into one longer mark.
    """
    runs = [list(r) for r in runs]
    while len(runs) > 1:
        lengths = [r[1] for r in runs]
        k = int(np.argmin(lengths))
        if lengths[k] >= min_ms:
            break
        if k == 0:
            runs[1][1] += runs[0][1]
            del runs[0]
        elif k == len(runs) - 1:
            runs[-2][1] += runs[-1][1]
            del runs[-1]
        else:
            merged = runs[k - 1][1] + runs[k][1] + (runs[k + 1][1] if k + 1 < len(runs) else 0.0)
            runs[k - 1][1] = merged
            del runs[k:k + 2]
    return [(bool(on), float(ms)) for on, ms in runs]


def durations_from_envelope(env: np.ndarray, frame_rate_hz: float, total_ms: float | None = None,
                            threshold_on: float = 0.55, threshold_off: float = 0.45,
                            min_ms: float = 10.0) -> list[tuple[bool, float]]:
    """Normalized envelope -> alternating [(is_on, duration_ms)] covering [0, total_ms].

    total_ms defaults to the end of the last frame.
    """
    hop_ms = 1000.0 / frame_rate_hz
    if total_ms is None:
        total_ms = (len(env) - 1) * hop_ms + 2 * FRAME_CENTRE_MS if len(env) else 0.0
    if len(env) == 0:
        return [(False, float(total_ms))] if total_ms > 0 else []
    states = to_key_states(env, threshold_on, threshold_off)
    change = np.flatnonzero(states[1:] != states[:-1]) + 1
    edges, last = [], 0.0
    for i in change:
        t = min(max(crossing_ms(env, int(i), bool(states[i]), hop_ms), last + 0.01), total_ms)
        edges.append(t)
        last = t
    bounds = [0.0] + edges + [float(total_ms)]
    runs, on = [], bool(states[0])
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            runs.append((on, b - a))
        on = not on
    return remove_glitches(runs, min_ms)
