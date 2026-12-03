"""M2 model: causal CNN + UNIDIRECTIONAL GRU + CTC over spectrograms, streaming.

Purpose: decode Morse straight from a narrow-band spectrogram, skipping the
         hand-made envelope/threshold steps; meant to be the most noise-robust,
         and causal so it runs live.
Owner:   Youssef
Constraints: causal convs (left padding in time only), unidirectional GRU,
             < 1M parameters, 43 output symbols (CTC_VOCAB).

Inputs:  contract spectrogram frames (dsp.frontend.stft, 20 ms / 5 ms), bins
         13-38 (406-1188 Hz), normalized by normalize(): each frame minus its
         median over frequency, / 20 dB (gain-invariant, causal). Tensor
         (batch, time, 26); optional GRU hidden state from the previous chunk.
Outputs: (log-probabilities (time, batch, len(CTC_VOCAB)), new hidden state).
         One output per 5 ms input frame.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from decoders.base import CTC_VOCAB

MAX_PARAMS = 1_000_000
N_FREQ = 26
TIME_KERNEL = 5


def normalize(spec_db: np.ndarray) -> np.ndarray:
    """(T, 26) dB frames -> gain-invariant features: frame minus its median over frequency, / 20 dB."""
    spec_db = np.asarray(spec_db, dtype=np.float32)
    if len(spec_db) == 0:
        return spec_db.reshape(0, N_FREQ)
    return np.clip((spec_db - np.median(spec_db, axis=1, keepdims=True)) / 20.0, -2.0, 4.0)


class CausalConvBlock(nn.Module):
    """Conv over (freq, time), padded on the left in time only, then optional pooling over freq."""

    def __init__(self, c_in: int, c_out: int, pool: bool) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=(3, TIME_KERNEL), padding=(1, 0))
        self.norm = nn.BatchNorm2d(c_out)
        self.pool = nn.MaxPool2d((2, 1)) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, F, T)
        x = F.pad(x, (TIME_KERNEL - 1, 0, 0, 0))
        return self.pool(F.gelu(self.norm(self.conv(x))))


class CNNGRUCTC(nn.Module):
    def __init__(self, n_freq: int = N_FREQ, hidden: int = 192, n_layers: int = 2,
                 channels: tuple[int, int, int] = (32, 32, 64), vocab_size: int = len(CTC_VOCAB)) -> None:
        super().__init__()
        self.blocks = nn.Sequential(CausalConvBlock(1, channels[0], pool=True),
                                    CausalConvBlock(channels[0], channels[1], pool=True),
                                    CausalConvBlock(channels[1], channels[2], pool=False))
        self.context_frames = len(self.blocks) * (TIME_KERNEL - 1)   # past frames each output needs
        freq_out = n_freq // 2 // 2
        self.project = nn.Linear(channels[2] * freq_out, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=n_layers, batch_first=True)
        self.output = nn.Linear(hidden, vocab_size)

    def encode(self, spec: torch.Tensor) -> torch.Tensor:
        """(B, T, F) -> (B, T, hidden) frame features from the causal CNN."""
        h = self.blocks(spec.transpose(1, 2).unsqueeze(1))          # (B, C, F', T)
        b, c, f, t = h.shape
        return F.gelu(self.project(h.permute(0, 3, 1, 2).reshape(b, t, c * f)))

    def forward(self, spec: torch.Tensor, hidden: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        out, hidden = self.gru(self.encode(spec), hidden)
        return self.output(out).log_softmax(-1).transpose(0, 1), hidden

    def stream(self, frames: torch.Tensor, context: torch.Tensor | None,
               hidden: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Process new frames (1, n, F) given the previous context frames; exact w.r.t. forward().

        Returns (log-probs (n, 1, V), new context (1, <= context_frames, F), new hidden).
        """
        context = frames[:, :0] if context is None else context
        joined = torch.cat([context, frames], dim=1)
        features = self.encode(joined)[:, context.shape[1]:]
        out, hidden = self.gru(features, hidden)
        new_context = joined[:, max(0, joined.shape[1] - self.context_frames):]
        return self.output(out).log_softmax(-1).transpose(0, 1), new_context, hidden


def count_parameters(model: nn.Module) -> int:
    """Must stay below MAX_PARAMS."""
    return sum(p.numel() for p in model.parameters())
