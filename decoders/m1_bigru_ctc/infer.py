"""M1 inference: durations -> text, behind the shared decode() interface.

Purpose: load a trained M1 checkpoint and decode duration sequences, offline or
         live (re-decodes a sliding window of recent durations each call).
Owner:   Youssef

Inputs:  new durations [(is_on, duration_ms), ...], state (holds the model and
         the duration window).
Outputs: (text, state) per decoders/base.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

from decoders.base import DecoderState, Durations

INPUT_KIND = "durations"


@dataclass
class M1State(DecoderState):
    model: torch.nn.Module | None = None
    window: Durations = field(default_factory=list)
    committed: str = ""


def load_model(checkpoint: Path, device: str = "cpu") -> torch.nn.Module:
    raise NotImplementedError


def greedy_ctc_decode(log_probs: torch.Tensor) -> str:
    """Best path: argmax, collapse repeats, drop blanks."""
    raise NotImplementedError


def init_state(checkpoint: Path = Path("checkpoints/m1.pt"), device: str = "cpu") -> M1State:
    raise NotImplementedError


def decode(durations: Durations, state: M1State | None) -> tuple[str, M1State]:
    raise NotImplementedError
