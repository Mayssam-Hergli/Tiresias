"""Train M1 (small Transformer or BiGRU + CTC) on synthetic durations.

Purpose: pre-train on data/synthetic, validate on held-out synthetic keyers;
         never train on the real test keyers (see eval/splits.py).
Owner:   Youssef

Inputs:  dataset from alignment/dataset.py (mode='durations'), hyperparameters.
Outputs: checkpoint file (*.pt, gitignored), training curves.
"""
from __future__ import annotations

from pathlib import Path


def train(data_dir: Path = Path("data/synthetic"), out_path: Path = Path("checkpoints/m1.pt"),
          kind: str = "bigru", epochs: int = 20, batch_size: int = 64, lr: float = 1e-3) -> None:
    raise NotImplementedError


def main() -> None:
    # TODO: argparse (--kind bigru|transformer)
    raise NotImplementedError


if __name__ == "__main__":
    main()
