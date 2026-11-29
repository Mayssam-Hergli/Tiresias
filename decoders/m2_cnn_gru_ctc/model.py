"""M2 model: CNN + UNIDIRECTIONAL GRU + CTC over spectrograms, streaming.

Purpose: decode Morse straight from a narrow-band spectrogram, skipping the
         hand-made envelope/threshold steps; meant to be the most noise-robust,
         and causal so it runs live.
Owner:   Youssef

Constraints: causal convs (left padding in time only), unidirectional GRU,
             < 1M parameters, ~40 output symbols (decoders/base.py CTC_VOCAB).

Inputs:  tensor (batch, 1, freq_bins, time) log-magnitude STFT (20 ms window,
         5 ms hop, from dsp/frontend.stft) cropped around the tone; optional
         GRU hidden state from the previous chunk.
Outputs: (log-probabilities (time', batch, len(CTC_VOCAB)), new hidden state).
"""
from __future__ import annotations

import torch
from torch import nn

from decoders.base import CTC_VOCAB

MAX_PARAMS = 1_000_000


class CNNGRUCTC(nn.Module):
    def __init__(self, n_freq: int = 32, hidden: int = 128, vocab_size: int = len(CTC_VOCAB)) -> None:
        super().__init__()
        # TODO: causal conv blocks (pool in freq only, keep time resolution)
        #       + nn.GRU(bidirectional=False) + linear
        raise NotImplementedError

    def forward(self, spec: torch.Tensor, hidden: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


def count_parameters(model: nn.Module) -> int:
    """Must stay below MAX_PARAMS."""
    raise NotImplementedError
