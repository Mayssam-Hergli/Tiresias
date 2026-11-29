"""E5: adaptation to a new fist.

BONUS: only once the definition of done is reached, never after day 6.

Purpose: CER before/after adaptation/ (calibration-phrase rescaling, quick M1
         fine-tune, FiLM fist embedding) on unseen keyers.
Owner:   Youssef

Inputs:  recorded sessions with a calibration phrase, adaptation/ methods.
Outputs: table + plot of CER gain per method.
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
