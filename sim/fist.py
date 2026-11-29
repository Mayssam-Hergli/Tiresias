"""Synthetic keying: turn text into key events with a human-like fist.

Purpose: simulate how a person keys Morse: timing jitter, speed drift,
         dash/dot ratio and stretched gaps, so models can be pre-trained
         without real recordings.
Owner:   Youssef

Inputs:  text to key, FistParams (or a random generator to sample them),
         optional fake clock offset/drift to exercise alignment/align.py.
Outputs: key log DataFrame (event, t_esp_ms, t_laptop_ms) incl. heartbeats, and
         aligned labels DataFrame (element, t_start_ms, t_end_ms), per
         docs/data_format.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FistParams:
    wpm: float = 20.0                 # base speed; dot unit = 1200 / wpm ms
    dash_dot_ratio: float = 3.0       # nominal 3
    jitter_std: float = 0.1           # relative std of each element duration
    speed_drift: float = 0.0          # relative WPM change over the session
    gap_stretch_symbol: float = 1.0   # multiplier on the 1-unit intra-letter gap
    gap_stretch_letter: float = 1.0   # multiplier on the 3-unit letter gap
    gap_stretch_word: float = 1.0     # multiplier on the 7-unit word gap


@dataclass
class ClockParams:
    offset_ms: float = 0.0            # ESP32 millis() at recorder start
    drift_ppm: float = 0.0            # ESP32 vs laptop clock rate error
    serial_latency_ms: float = 2.0    # mean arrival delay (+ jitter)
    heartbeat_ms: float = 1000.0


def sample_fist(rng: np.random.Generator) -> FistParams:
    """Draw a random but plausible fist."""
    raise NotImplementedError


def text_to_elements(text: str) -> list[str]:
    """Text -> nominal element sequence (dot, dash, gap_symbol, gap_letter, gap_word)."""
    raise NotImplementedError


def simulate_keying(text: str, params: FistParams, rng: np.random.Generator,
                    start_ms: float = 500.0) -> pd.DataFrame:
    """Return the ground-truth labels (element, t_start_ms, t_end_ms) on the audio timeline."""
    raise NotImplementedError


def labels_to_key_log(labels: pd.DataFrame, clock: ClockParams, rng: np.random.Generator) -> pd.DataFrame:
    """Labels -> key log (event, t_esp_ms, t_laptop_ms) with heartbeats, as the recorder would write it."""
    raise NotImplementedError
