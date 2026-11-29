"""M1 model: small Transformer or BiGRU + CTC over duration sequences.

Purpose: map a sequence of key-state durations to characters without hand-set
         thresholds. Both encoders are kept behind build_model() until we pick one.
Owner:   Youssef

Inputs:  tensor (batch, time, features); features per run, e.g.
         [is_on, log(duration_ms), duration / running median].
Outputs: log-probabilities (time, batch, len(CTC_VOCAB)) for CTC (blank = index 0).
"""
from __future__ import annotations

import torch
from torch import nn

from decoders.base import CTC_VOCAB


class BiGRUCTC(nn.Module):
    def __init__(self, n_features: int = 3, hidden: int = 128, n_layers: int = 2,
                 vocab_size: int = len(CTC_VOCAB)) -> None:
        super().__init__()
        # TODO: layers
        raise NotImplementedError

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class SmallTransformerCTC(nn.Module):
    def __init__(self, n_features: int = 3, d_model: int = 128, n_heads: int = 4, n_layers: int = 3,
                 vocab_size: int = len(CTC_VOCAB)) -> None:
        super().__init__()
        # TODO: input projection + positional encoding + TransformerEncoder + linear
        raise NotImplementedError

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def build_model(kind: str = "bigru", **kwargs) -> nn.Module:
    """kind: 'bigru' or 'transformer'."""
    raise NotImplementedError
