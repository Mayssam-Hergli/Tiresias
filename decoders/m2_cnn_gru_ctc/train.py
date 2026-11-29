"""Train M2 (streaming CNN + GRU + CTC) on synthetic spectrograms.

Purpose: pre-train on data/synthetic audio, then evaluate on recorded files.
Owner:   Youssef

Inputs:  dataset from alignment/dataset.py (mode='spectrogram'), hyperparameters.
Outputs: checkpoint file (*.pt, gitignored), training curves, parameter count (< 1M).
"""
from __future__ import annotations

from pathlib import Path


def train(data_dir: Path = Path("data/synthetic"), out_path: Path = Path("checkpoints/m2.pt"),
          epochs: int = 20, batch_size: int = 32, lr: float = 1e-3) -> None:
    raise NotImplementedError


def main() -> None:
    # TODO: argparse
    raise NotImplementedError


if __name__ == "__main__":
    main()
