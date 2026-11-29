"""BONUS. FiLM fist embedding.

BONUS: only once the definition of done is reached, never after day 6.

Purpose: encode a keyer's fist (from a short window of durations or the
         operator_id features) into an embedding, and use FiLM (per-channel
         gamma/beta) to condition M1's hidden layers on it.
Owner:   TBD

Inputs:  durations window or fist feature vector; M1 hidden activations.
Outputs: fist embedding; modulated activations.
"""
from __future__ import annotations

import torch
from torch import nn


class FistEncoder(nn.Module):
    def __init__(self, n_in: int, emb_dim: int = 16) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class FiLM(nn.Module):
    def __init__(self, emb_dim: int, n_channels: int) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, h: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """h * gamma(emb) + beta(emb)."""
        raise NotImplementedError
