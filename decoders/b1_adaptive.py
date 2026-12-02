"""B1: adaptive mark/space clustering Morse decoder (baseline).

Purpose: cluster mark (key-down) durations into dot/dash and space (key-up)
         durations into symbol/letter/word gaps with k-means on log durations
         over a sliding window, so the decoder follows each keyer's speed,
         dash/dot ratio and gap stretching as they change.
Owner:   Mayssam (built by Youssef)

Inputs:  new durations [(is_on, duration_ms), ...] from dsp/durations.py, state.
Outputs: (text, state) per the decode() interface in decoders/base.py; the state
         exposes the current cluster centers and speed estimate (for the dashboard).
         Online and causal: each element is classified when it arrives, with
         the clusters fitted on the window that includes it.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from common.morse import unit_ms as paris_unit_ms
from decoders.base import DecoderState, Durations
from decoders.timing import LetterAssembler, best_kmeans_1d, kmeans_1d

INPUT_KIND = "durations"
MIN_MARKS, MIN_GAPS = 2, 6        # before that, thresholds come from the speed estimate
SEPARATION = np.log(1.8)          # two mark clusters must differ by x1.8 to be dot and dash


@dataclass
class B1State(DecoderState):
    method: str = "kmeans"
    window: int = 50                            # durations kept for refitting
    unit_ms: float = 60.0                       # online dot-length (speed) estimate
    mark_centers: np.ndarray | None = None      # [dot, dash] ms
    space_centers: np.ndarray | None = None     # [symbol, letter, word] ms
    marks: deque = field(default_factory=lambda: deque(maxlen=50))
    gaps: deque = field(default_factory=lambda: deque(maxlen=50))
    assembler: LetterAssembler = field(default_factory=LetterAssembler)

    @property
    def wpm(self) -> float:
        return 1200.0 / self.unit_ms


def fit_marks(marks: np.ndarray, unit: float) -> tuple[float, np.ndarray | None]:
    """(dot/dash threshold ms, centers or None) from the recent marks."""
    if len(marks) >= MIN_MARKS:
        logs = np.log(marks)
        c = kmeans_1d(logs, np.quantile(logs, [0.2, 0.8]))
        if c[1] - c[0] >= SEPARATION:
            return float(np.exp(c.mean())), np.exp(c)
    return 2.0 * unit, None


def fit_gaps(gaps: np.ndarray, unit: float) -> tuple[float, float, np.ndarray | None]:
    """(symbol/letter, letter/word thresholds ms, centers or None) from the recent gaps."""
    default = (2.0 * unit, 5.0 * unit, None)
    if len(gaps) < MIN_GAPS:
        return default
    logs = np.log(gaps)
    c = best_kmeans_1d(logs, [np.log(unit * np.array([1.0, 3.0, 7.0])),
                              np.quantile(logs, [0.2, 0.65, 0.95]), np.quantile(logs, [0.3, 0.8, 0.97])])
    if c is None or c[1] - c[0] < np.log(1.5):
        return default
    t1 = float(np.exp((c[0] + c[1]) / 2))
    if c[2] - c[1] < np.log(1.5):  # no word gaps in the window yet
        return t1, max(5.0 * unit, 1.6 * float(np.exp(c[1]))), None
    return t1, float(np.exp((c[1] + c[2]) / 2)), np.exp(c)


def update_unit(state: B1State, marks: np.ndarray) -> None:
    """Speed estimate: the dot cluster when dots and dashes are both present. With one
    kind of mark only, compare it with the shortest gaps (a symbol gap is ~1 dot)."""
    if state.mark_centers is not None:
        state.unit_ms = float(state.mark_centers[0])
        return
    typical = float(np.median(marks))
    if len(state.gaps) >= 2:
        short_gap = float(np.quantile(np.array(state.gaps), 0.2))
        state.unit_ms = typical if typical < 2.0 * short_gap else typical / 3.0
    else:
        state.unit_ms = typical if typical < 2.0 * state.unit_ms else typical / 3.0


def classify_elements(durations: Durations, state: B1State) -> list[str]:
    """Classify each duration as it arrives (updates the state)."""
    out = []
    for on, duration in durations:
        if on:
            state.marks.append(duration)
            marks = np.array(state.marks)
            threshold, state.mark_centers = fit_marks(marks, state.unit_ms)
            update_unit(state, marks)
            out.append("dot" if duration < threshold else "dash")
        else:
            if state.assembler.code or state.assembler.emitted_any:  # leading silence: not a gap
                state.gaps.append(duration)
            t1, t2, state.space_centers = fit_gaps(np.array(state.gaps), state.unit_ms)
            out.append("gap_symbol" if duration < t1 else "gap_letter" if duration < t2 else "gap_word")
    return out


def init_state(method: str = "kmeans", window: int = 50, wpm: float = 20.0) -> B1State:
    if method != "kmeans":
        raise ValueError("only method='kmeans' is implemented")
    return B1State(method=method, window=window, unit_ms=paris_unit_ms(wpm),
                   marks=deque(maxlen=window), gaps=deque(maxlen=window))


def decode(durations: Durations, state: B1State | None) -> tuple[str, B1State]:
    state = state or init_state()
    text = ""
    for on, duration in durations:
        text += state.assembler.push(classify_elements([(on, duration)], state)[0])
        state.t_ms += duration
    return text, state
