"""BONUS. M3: M2 acoustic model + CharLM beam search, streaming.

Purpose: decode like M2, but replace greedy CTC with a prefix beam search that
         adds a character language model (shallow fusion). Text is committed
         when every beam agrees, so it streams like M2 with a little delay.
Owner:   Youssef

Inputs:  new audio chunk (np.ndarray, 8 kHz mono float32), state.
Outputs: (text, state) per decoders/base.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from decoders.base import DecoderState
from decoders.m2_cnn_gru_ctc import infer as m2
from decoders.m3_lm.beam_search import PrefixBeamSearch
from decoders.m3_lm.lm import DEFAULT_PATH, CharLM, load_lm

INPUT_KIND = "audio"
ALPHA, BETA, BEAM = 0.6, 1.5, 12


@dataclass
class M3State(DecoderState):
    lm: object | None = None
    beams: list = field(default_factory=list)
    acoustic: m2.M2State | None = None
    search: PrefixBeamSearch | None = None
    emitted: str = ""


def init_state(checkpoint: Path = m2.DEFAULT_CHECKPOINT, lm: CharLM | Path = DEFAULT_PATH,
               alpha: float = ALPHA, beta: float = BETA, beam: int = BEAM, device: str = "cpu",
               model=None) -> M3State:
    """lm: a CharLM or the path of a saved one (built and saved on first use)."""
    language_model = lm if isinstance(lm, CharLM) else load_lm(lm)
    acoustic = m2.M2State(model=model or m2.load_model(checkpoint, device), device=device)
    return M3State(lm=language_model, acoustic=acoustic,
                   search=PrefixBeamSearch(language_model, beam, alpha, beta))


def decode(audio: np.ndarray, state: M3State | None) -> tuple[str, M3State]:
    state = state or init_state()
    log_probs = m2.frame_log_probs(audio, state.acoustic)
    state.t_ms = state.acoustic.t_ms
    if len(log_probs):
        state.search.step(log_probs)
    text = state.search.commit()
    # a long run of blanks (silence) means the beams have settled: emit the best one
    if len(log_probs) >= 40 and float(np.mean(np.argmax(log_probs[-40:], axis=1) == 0)) == 1.0:
        best = state.search.best()
        tail = best[len(state.search.committed):]
        if tail:
            state.search.committed = best
            state.search.beams = {"": max(state.search.beams.values(), key=lambda s: max(s))}
            text += tail
    if not state.emitted:
        text = text.lstrip()
    state.emitted += text
    state.beams = list(state.search.beams)
    return text, state
