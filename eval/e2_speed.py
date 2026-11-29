"""E2: accuracy vs keying speed.

Purpose: CER vs WPM and vs within-session speed changes (does B1's speed
         tracking / M1 follow a fist that speeds up or slows down?).
Owner:   Youssef

Inputs:  simulated sessions over a WPM grid and drift levels; recorded sessions.
Outputs: results CSV + CER-vs-WPM plot in report/figures/.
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
