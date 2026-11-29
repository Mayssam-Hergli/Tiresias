"""B1: adaptive mark/space clustering Morse decoder (baseline).

Purpose: cluster mark (key-down) durations into dot/dash and space (key-up)
         durations into symbol/letter/word gaps with k-means or a GMM, and track
         the keying speed online so the decoder follows speed changes.
Owner:   Mayssam

Inputs:  new durations [(is_on, duration_ms), ...] from dsp/durations.py, state.
Outputs: (text, state) per the decode() interface in decoders/base.py; the state
         exposes current cluster centers and speed estimate (for the dashboard).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from decoders.base import DecoderState, Durations

INPUT_KIND = "durations"


@dataclass
class B1State(DecoderState):
    method: str = "kmeans"                      # 'kmeans' or 'gmm'
    window: int = 50                            # durations kept for refitting
    unit_ms: float = 60.0                       # online dot-length (speed) estimate
    mark_centers: np.ndarray | None = None      # [dot, dash] ms
    space_centers: np.ndarray | None = None     # [symbol, letter, word] ms
    history: Durations = field(default_factory=list)
    symbol_buffer: str = ""


def fit_mark_space(durations: Durations, method: str = "kmeans") -> tuple[np.ndarray, np.ndarray]:
    """Return (mark_centers[2], space_centers[3]) in ms, sorted ascending.
    method='gmm' also uses the variances for soft decisions."""
    raise NotImplementedError


def track_speed(state: B1State, new_durations: Durations) -> B1State:
    """Online speed tracking: update unit_ms (e.g. EMA over recent dots) and
    rescale the cluster centers between refits."""
    raise NotImplementedError


def classify_elements(durations: Durations, state: B1State) -> list[str]:
    raise NotImplementedError


def init_state(method: str = "kmeans", window: int = 50) -> B1State:
    raise NotImplementedError


def decode(durations: Durations, state: B1State | None) -> tuple[str, B1State]:
    raise NotImplementedError
