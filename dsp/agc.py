"""Automatic gain control.

Purpose: normalize the tone level so the envelope threshold works whether the
         buzzer is near or far from the mic.
Owner:   Mayssam

Inputs:  bandpassed audio or per-frame tone power (np.ndarray).
Outputs: gain-normalized signal of the same shape; a stateful streaming version.
"""
from __future__ import annotations

import numpy as np


def agc(x: np.ndarray, rate_hz: float, target: float = 1.0,
        attack_ms: float = 5.0, release_ms: float = 500.0) -> np.ndarray:
    """Fast attack / slow release gain normalization."""
    raise NotImplementedError


class AGCStream:
    """AGC that keeps its gain state between chunks (for live/)."""

    def __init__(self, rate_hz: float, target: float = 1.0,
                 attack_ms: float = 5.0, release_ms: float = 500.0) -> None:
        raise NotImplementedError

    def process(self, chunk: np.ndarray) -> np.ndarray:
        raise NotImplementedError
