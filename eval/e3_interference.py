"""E3: robustness to interference.

Purpose: CER with interfering signals: a second tone near 700 Hz at several
         frequency offsets and levels, talking, music.
Owner:   Youssef

Inputs:  clean sessions, interferer types / offsets / levels, decoders.
Outputs: results CSV + plots in report/figures/.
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
