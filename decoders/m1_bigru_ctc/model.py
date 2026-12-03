"""M1 model: BiGRU (or small Transformer) + CTC over duration sequences.

Purpose: map a sequence of key-state durations to characters without hand-set
         thresholds. Both encoders are kept behind build_model(); BiGRU is the default.
Owner:   Youssef

Inputs:  durations [(is_on, duration_ms), ...] -> features() -> tensor
         (batch, time, 3): [is_on, log(duration / 100 ms), log(duration / median mark)].
         The last feature makes the model speed-invariant.
Outputs: log-probabilities (time, batch, len(CTC_VOCAB)) for CTC (blank = index 0).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from decoders.base import CTC_VOCAB

N_FEATURES = 3
MAX_DURATION_MS = 5000.0  # longer silences carry no more information


def features(durations: list[tuple[bool, float]]) -> np.ndarray:
    """(T, 3) float32 features for one duration sequence."""
    if not durations:
        return np.zeros((0, N_FEATURES), dtype=np.float32)
    on = np.array([float(o) for o, _ in durations], dtype=np.float32)
    ms = np.clip(np.array([d for _, d in durations], dtype=np.float32), 1.0, MAX_DURATION_MS)
    marks = ms[on > 0]
    reference = float(np.median(marks)) if len(marks) else 100.0
    return np.column_stack([on, np.log(ms / 100.0), np.clip(np.log(ms / reference), -3.0, 4.0)]).astype(np.float32)


def padding_mask(lengths: torch.Tensor, t_max: int) -> torch.Tensor:
    """True where a position is padding: (batch, t_max)."""
    return torch.arange(t_max, device=lengths.device)[None, :] >= lengths[:, None]


class BiGRUCTC(nn.Module):
    def __init__(self, n_features: int = N_FEATURES, hidden: int = 128, n_layers: int = 2,
                 vocab_size: int = len(CTC_VOCAB), dropout: float = 0.1) -> None:
        super().__init__()
        self.input = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, num_layers=n_layers, batch_first=True, bidirectional=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.output = nn.Linear(2 * hidden, vocab_size)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(self.input(x), lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        return self.output(out).log_softmax(-1).transpose(0, 1)


class SmallTransformerCTC(nn.Module):
    def __init__(self, n_features: int = N_FEATURES, d_model: int = 128, n_heads: int = 4, n_layers: int = 3,
                 vocab_size: int = len(CTC_VOCAB), dropout: float = 0.1, max_len: int = 4096) -> None:
        super().__init__()
        self.input = nn.Linear(n_features, d_model)
        position = torch.arange(max_len)[:, None]
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(position * div), torch.cos(position * div)
        self.register_buffer("positional", pe, persistent=False)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        h = self.input(x) + self.positional[: x.shape[1]]
        h = self.encoder(h, src_key_padding_mask=padding_mask(lengths, x.shape[1]))
        return self.output(h).log_softmax(-1).transpose(0, 1)


def build_model(kind: str = "bigru", **kwargs) -> nn.Module:
    """kind: 'bigru' or 'transformer'."""
    if kind == "bigru":
        return BiGRUCTC(**kwargs)
    if kind == "transformer":
        return SmallTransformerCTC(**kwargs)
    raise ValueError(f"kind must be 'bigru' or 'transformer', got {kind!r}")
