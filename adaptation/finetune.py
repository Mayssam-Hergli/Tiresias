"""BONUS. Quick M1 fine-tune on the calibration phrase.

BONUS: only once the definition of done is reached, never after day 6.

Purpose: a few gradient steps on the new keyer's calibration phrase (most
         layers frozen) so M1 fits their fist.
Owner:   TBD

Inputs:  trained M1 model, calibration durations + phrase text.
Outputs: adapted M1 model (not saved to the repo).
"""
from __future__ import annotations

import torch

from decoders.base import Durations


def finetune_m1(model: torch.nn.Module, durations: Durations, phrase: str,
                steps: int = 50, lr: float = 1e-4, freeze_encoder: bool = True) -> torch.nn.Module:
    raise NotImplementedError
