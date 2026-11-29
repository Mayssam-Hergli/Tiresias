"""E4: sim-to-real gap.

Purpose: models trained on synthetic data only: compare CER on held-out
         synthetic keyers vs real keyers (leave-one-keyer-out, eval/splits.py).
Owner:   Youssef

Inputs:  trained checkpoints, synthetic test set, recorded sessions.
Outputs: table of synthetic vs real CER per decoder.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

OUT_DIR = Path("report/figures")


def run(out_dir: Path = OUT_DIR) -> pd.DataFrame:
    raise NotImplementedError


def plot(results: pd.DataFrame, out_path: Path) -> None:
    raise NotImplementedError


def main() -> None:
    # TODO: argparse
    raise NotImplementedError


if __name__ == "__main__":
    main()
