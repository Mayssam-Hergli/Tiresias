"""E1: accuracy vs noise (SNR), down to below audible.

Purpose: CER of B0, B1, M1, M2 as SNR drops (white noise + recorded conditions),
         down to SNRs where a human can no longer hear the tone.
Owner:   Youssef

Inputs:  clean sessions (synthetic + recorded), SNR grid, decoders via decoders/base.py.
Outputs: results CSV + CER-vs-SNR plot in report/figures/.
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
