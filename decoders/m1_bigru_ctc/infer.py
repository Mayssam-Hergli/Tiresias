"""M1 inference: durations -> text, behind the shared decode() interface.

Purpose: load a trained M1 checkpoint and decode duration sequences, offline or
         live. The BiGRU needs right context, so each call re-decodes a sliding
         window of recent durations and commits text only up to the last word
         gap that has LOOKAHEAD_RUNS runs after it; CONTEXT_RUNS committed runs
         stay in the window as left context. A silence of END_FACTOR x the
         median mark (the front end's word-gap flush, or the end of a file)
         commits everything. Long inputs are fed in slices, so a 10-minute
         recording never becomes one huge sequence.
Owner:   Youssef

Inputs:  new durations [(is_on, duration_ms), ...], state (holds the model and
         the duration window).
Outputs: (text, state) per decoders/base.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from common.morse import CTC_VOCAB
from decoders.base import DecoderState, Durations
from decoders.m1_bigru_ctc.model import build_model, features

INPUT_KIND = "durations"
DEFAULT_CHECKPOINT = Path("checkpoints/m1.pt")
CONTEXT_RUNS = 40
LOOKAHEAD_RUNS = 16
MIN_PENDING = 24
SLICE_RUNS = 200
END_FACTOR = 4.0


@dataclass
class M1State(DecoderState):
    model: torch.nn.Module | None = None
    window: Durations = field(default_factory=list)
    committed: str = ""
    n_context: int = 0          # runs at the start of the window that are already committed
    device: str = "cpu"


def load_model(checkpoint: Path, device: str = "cpu") -> torch.nn.Module:
    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"{checkpoint} not found: train it with "
                                f"python -m decoders.m1_bigru_ctc.train --out {checkpoint}")
    data = torch.load(checkpoint, map_location=device)
    model = build_model(**data["config"])
    model.load_state_dict(data["state_dict"])
    return model.to(device).eval()


def greedy_path(log_probs: torch.Tensor) -> list[tuple[str, int]]:
    """Best path of one sequence (time, vocab): [(char, first frame), ...] after collapsing."""
    best = log_probs.argmax(-1).cpu().numpy()
    out, previous = [], 0
    for t, k in enumerate(best):
        if k != 0 and k != previous:
            out.append((CTC_VOCAB[k], t))
        previous = k
    return out


def greedy_ctc_decode(log_probs: torch.Tensor) -> str:
    """Best path: argmax, collapse repeats, drop blanks. log_probs: (time, vocab) or (time, 1, vocab)."""
    if log_probs.ndim == 3:
        log_probs = log_probs[:, 0]
    return "".join(char for char, _ in greedy_path(log_probs))


def init_state(checkpoint: Path = DEFAULT_CHECKPOINT, device: str = "cpu") -> M1State:
    return M1State(model=load_model(checkpoint, device), device=device)


def _run(state: M1State) -> list[tuple[str, int]]:
    x = torch.from_numpy(features(state.window))[None].to(state.device)
    with torch.no_grad():
        log_probs = state.model(x, torch.tensor([len(state.window)]))
    return greedy_path(log_probs[:, 0])


def _keep_from(state: M1State, start: int) -> None:
    """Drop runs before `start`, keeping up to CONTEXT_RUNS of them as left context."""
    first = max(0, start - CONTEXT_RUNS)
    state.window = state.window[first:]
    state.n_context = start - first


def _step(state: M1State, at_end: bool) -> str:
    pending = len(state.window) - state.n_context
    if pending <= 0 or (pending < MIN_PENDING and not at_end):
        return ""
    chars = [(c, t) for c, t in _run(state) if t >= state.n_context]
    if at_end:
        text = "".join(c for c, _ in chars).strip()
        _keep_from(state, len(state.window))
        return text + " " if text else ""
    spaces = [t for c, t in chars if c == " " and t < len(state.window) - LOOKAHEAD_RUNS]
    if not spaces:
        return ""
    boundary = spaces[-1]
    text = "".join(c for c, t in chars if t <= boundary)
    _keep_from(state, boundary + 1)
    return text


def _ends_transmission(state: M1State) -> bool:
    if not state.window or state.window[-1][0]:
        return False
    marks = [d for on, d in state.window if on]
    return bool(marks) and state.window[-1][1] >= END_FACTOR * float(np.median(marks))


def decode(durations: Durations, state: M1State | None) -> tuple[str, M1State]:
    state = state or init_state()
    text = ""
    for i in range(0, len(durations), SLICE_RUNS):
        piece = list(durations[i:i + SLICE_RUNS])
        state.window.extend(piece)
        state.t_ms += sum(d for _, d in piece)
        text += _step(state, _ends_transmission(state))
    state.committed += text
    return text, state
