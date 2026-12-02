"""Synthetic keying: turn text into labelled key-down intervals with a human-like fist.

Purpose: simulate how a person keys Morse (speed, dash/dot ratio, timing
         jitter, stretched gaps, slow speed drift), so models can be
         pre-trained without real recordings; and produce the key log the
         recorder would have written, with a fake ESP32 clock offset/drift and
         serial latency, to exercise alignment/align.py.
Owner:   Youssef

Inputs:  text to key, FistParams (or a Generator to sample them), ClockParams.
Outputs: aligned labels DataFrame (element, t_start_ms, t_end_ms) on the
         audio timeline; key log DataFrame (event, t_esp_ms, t_laptop_ms)
         including heartbeats (docs/data_format.md).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from common.morse import MARKS, normalize_text, text_to_elements, unit_ms


@dataclass(frozen=True)
class FistParams:
    """One synthetic keyer, constant within a file."""

    wpm: float = 20.0                 # base speed; dot = 1200 / wpm ms
    dash_dot_ratio: float = 3.0       # nominal 3
    jitter: float = 0.0               # std of each element's duration error, in dots
    gap_stretch_symbol: float = 1.0   # multiplier on the 1-unit intra-letter gap
    gap_stretch_letter: float = 1.0   # multiplier on the 3-unit letter gap
    gap_stretch_word: float = 1.0     # multiplier on the 7-unit word gap
    speed_drift: float = 0.0          # std of the per-element random-walk step of log(speed)
    max_speed_change: float = 0.25    # the walk is clipped to +/- this fraction of wpm


def sample_fist(rng: np.random.Generator) -> FistParams:
    """Draw a random but plausible fist.

    Gap stretches are drawn so a word gap stays clearly longer (x1.5) than a
    letter gap, and a letter gap clearly longer than a symbol gap.
    """
    symbol = rng.uniform(0.7, 1.4)
    letter = rng.uniform(max(0.8, 0.5 * symbol), 2.0)
    word = rng.uniform(max(0.8, 1.5 * 3 * letter / 7), 2.5)
    return FistParams(
        wpm=float(rng.uniform(5.0, 40.0)),
        dash_dot_ratio=float(rng.uniform(2.5, 4.0)),
        jitter=float(rng.uniform(0.0, 0.25)),
        gap_stretch_symbol=float(symbol),
        gap_stretch_letter=float(letter),
        gap_stretch_word=float(word),
        speed_drift=float(rng.uniform(0.0, 0.01)),
    )


def nominal_units(params: FistParams) -> dict[str, float]:
    """Length of each element in dots for this fist (before jitter and drift)."""
    return {
        "dot": 1.0,
        "dash": params.dash_dot_ratio,
        "gap_symbol": 1.0 * params.gap_stretch_symbol,
        "gap_letter": 3.0 * params.gap_stretch_letter,
        "gap_word": 7.0 * params.gap_stretch_word,
    }


def speed_factors(n: int, params: FistParams, rng: np.random.Generator) -> np.ndarray:
    """Per-element speed multipliers: a clipped random walk of log(speed) starting at 1."""
    if n == 0:
        return np.ones(0)
    steps = rng.normal(0.0, params.speed_drift, size=n)
    steps[0] = 0.0
    limit = np.log1p(params.max_speed_change)
    return np.exp(np.clip(np.cumsum(steps), -limit, limit))


def element_durations_ms(elements: list[str], params: FistParams,
                         rng: np.random.Generator) -> np.ndarray:
    """Duration of every element in ms, with drift and jitter; never below 0.3 dot."""
    units = nominal_units(params)
    dot_ms = unit_ms(params.wpm) / speed_factors(len(elements), params, rng)
    nominal = np.array([units[e] for e in elements]) * dot_ms
    jittered = nominal + rng.normal(0.0, params.jitter, size=len(elements)) * dot_ms
    return np.maximum(jittered, 0.3 * dot_ms)


def simulate_keying(text: str, params: FistParams, rng: np.random.Generator,
                    start_ms: float = 500.0) -> pd.DataFrame:
    """Ground-truth labels (element, t_start_ms, t_end_ms) on the audio timeline.

    Contiguous rows, first and last are marks (the text is normalized and stripped).
    """
    elements = text_to_elements(normalize_text(text))
    ends = start_ms + np.cumsum(element_durations_ms(elements, params, rng))
    starts = np.concatenate([[start_ms], ends[:-1]])
    return pd.DataFrame({"element": pd.Series(elements, dtype=object),
                         "t_start_ms": starts, "t_end_ms": ends})


# ---------------------------------------------------------------- fake ESP32 clock and key log

@dataclass(frozen=True)
class ClockParams:
    """How the simulated key log relates to the audio clock."""

    esp_boot_s: float = 30.0            # ESP32 uptime at the first audio sample
    drift_ppm: float = 0.0              # ESP32 clock rate error (positive: runs fast)
    latency_ms: tuple[float, float] = (1.0, 5.0)  # serial arrival delay range
    acoustic_delay_ms: float = 20.0     # key edge -> tone in the audio
    first_heartbeat_s: float = -0.5     # audio-clock time of the first heartbeat


def sample_clock(rng: np.random.Generator) -> ClockParams:
    return ClockParams(
        esp_boot_s=float(rng.uniform(1.0, 600.0)),
        drift_ppm=float(rng.uniform(-50.0, 50.0)),
        acoustic_delay_ms=float(rng.uniform(5.0, 60.0)),
        first_heartbeat_s=float(rng.uniform(-1.0, 0.0)),
    )


def esp_ms(t_audio_s: np.ndarray, clock: ClockParams) -> np.ndarray:
    """ESP32 clock reading (ms) at audio-clock times t_audio_s, at µs resolution."""
    t = (np.asarray(t_audio_s, dtype=np.float64) + clock.esp_boot_s) * (1 + clock.drift_ppm * 1e-6)
    return np.round(t * 1e6) / 1000.0


def labels_to_key_log(labels: pd.DataFrame, duration_s: float, clock: ClockParams,
                      rng: np.random.Generator) -> pd.DataFrame:
    """Labels -> the key log the recorder would have written (with heartbeats).

    The key moves acoustic_delay_ms before the tone appears in the audio; each
    line reaches the laptop after a random serial latency.
    """
    marks = labels[labels["element"].isin(MARKS)]
    delay_s = clock.acoustic_delay_ms / 1000.0
    press_s = marks["t_start_ms"].to_numpy() / 1000.0 - delay_s
    release_s = marks["t_end_ms"].to_numpy() / 1000.0 - delay_s
    key_s = np.column_stack([press_s, release_s]).ravel()
    key_events = np.tile(np.array(["press", "release"], dtype=object), len(marks))
    beat_s = np.arange(clock.first_heartbeat_s, duration_s, 1.0)

    event_s = np.concatenate([key_s, beat_s])
    events = np.concatenate([key_events, np.full(len(beat_s), "heartbeat", dtype=object)])
    arrival_ms = (event_s * 1000.0) + rng.uniform(*clock.latency_ms, size=len(event_s))
    order = np.argsort(arrival_ms, kind="stable")
    return pd.DataFrame({"event": events[order], "t_esp_ms": esp_ms(event_s[order], clock),
                         "t_laptop_ms": arrival_ms[order]})


def true_alignment(clock: ClockParams) -> dict[str, float | str]:
    """What alignment/align.py should recover, in its fit convention
    t_laptop = offset + (1 + drift) * t_esp, plus the audio lag."""
    rate = 1.0 + clock.drift_ppm * 1e-6
    return {
        "method": "exact",
        "offset_ms": -clock.esp_boot_s * 1000.0,
        "drift_ppm": (1.0 / rate - 1.0) * 1e6,
        "lag_ms": clock.acoustic_delay_ms,
        "residual_ms": 0.0,
    }
