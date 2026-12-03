"""M2 inference: audio chunk -> STFT -> text, streaming, behind decode().

Purpose: load a trained M2 checkpoint and decode audio chunk by chunk, carrying
         the unframed audio tail, the CNN's context frames, the GRU hidden state
         and the last CTC symbol between calls. Causal end to end, so text is
         committed as soon as the model emits it, and chunking never changes it.
Owner:   Youssef

Inputs:  new audio chunk (np.ndarray, 8 kHz mono float32), state.
Outputs: (text, state) per decoders/base.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from common.morse import CTC_VOCAB
from decoders.base import DecoderState
from decoders.m2_cnn_gru_ctc.model import CNNGRUCTC, normalize
from dsp.frontend import stft

INPUT_KIND = "audio"
SAMPLE_RATE = 8_000
FRAME_LEN, HOP = 160, 40
M2_BINS = slice(13, 39)  # 406-1188 Hz (contract)
DEFAULT_CHECKPOINT = Path("checkpoints/m2.pt")


@dataclass
class M2State(DecoderState):
    model: torch.nn.Module | None = None
    hidden: torch.Tensor | None = None       # GRU hidden state
    audio_tail: np.ndarray | None = None     # samples not yet covered by a full STFT frame
    context: torch.Tensor | None = None      # last input frames the causal CNN still needs
    last_symbol: int = 0                     # for CTC repeat collapsing across chunks
    emitted_any: bool = False
    device: str = "cpu"


def compute_spectrogram(audio: np.ndarray, tone_hz: float | None = None,
                        sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """dsp.frontend.stft (20 ms / 5 ms), cropped to the contract M2 band. Shape (time, 26).

    tone_hz is ignored: the 406-1188 Hz band covers every tone the contract allows.
    """
    return stft(audio, sample_rate=sample_rate)[M2_BINS].T.astype(np.float32)


def load_model(checkpoint: Path, device: str = "cpu") -> torch.nn.Module:
    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"{checkpoint} not found: train it with "
                                f"python -m decoders.m2_cnn_gru_ctc.train --out {checkpoint}")
    data = torch.load(checkpoint, map_location=device)
    model = CNNGRUCTC(**data["config"])
    model.load_state_dict(data["state_dict"])
    return model.to(device).eval()


def init_state(checkpoint: Path = DEFAULT_CHECKPOINT, device: str = "cpu") -> M2State:
    return M2State(model=load_model(checkpoint, device), device=device)


def _greedy(log_probs: torch.Tensor, state: M2State) -> str:
    """Best path over (time, vocab), continuing the collapse from the previous chunk."""
    text = []
    for k in log_probs.argmax(-1).tolist():
        if k != 0 and k != state.last_symbol:
            char = CTC_VOCAB[k]
            if char != " " or state.emitted_any:  # no leading space
                text.append(char)
                state.emitted_any = True
        state.last_symbol = k
    return "".join(text)


def frame_log_probs(audio: np.ndarray, state: M2State) -> np.ndarray:
    """Run new audio through the streaming model: (new frames, vocab) natural-log probabilities.

    Shared by M2's greedy decode and M3's beam search.
    """
    audio = np.asarray(audio, dtype=np.float32)
    buffer = audio if state.audio_tail is None else np.concatenate([state.audio_tail, audio])
    n_frames = 1 + (len(buffer) - FRAME_LEN) // HOP if len(buffer) >= FRAME_LEN else 0
    state.audio_tail = buffer[n_frames * HOP:]
    state.t_ms += len(audio) / SAMPLE_RATE * 1000.0
    if n_frames == 0:
        return np.zeros((0, len(CTC_VOCAB)), dtype=np.float32)
    frames = normalize(compute_spectrogram(buffer[: (n_frames - 1) * HOP + FRAME_LEN]))
    x = torch.from_numpy(frames)[None].to(state.device)
    with torch.no_grad():
        log_probs, state.context, state.hidden = state.model.stream(x, state.context, state.hidden)
    return log_probs[:, 0].cpu().numpy()


def decode(audio: np.ndarray, state: M2State | None) -> tuple[str, M2State]:
    state = state or init_state()
    log_probs = frame_log_probs(audio, state)
    return (_greedy(torch.from_numpy(log_probs), state) if len(log_probs) else ""), state
