"""E6: operator identification.

Purpose: identification accuracy (first half enrols, second half tests) and
         unknown-operator EER (each keyer in turn is the unknown), per
         eval/splits.py and operator_id/.
Owner:   Youssef

Inputs:  recorded sessions + aligned labels, operator_id models.
Outputs: accuracy, confusion matrix, EER, DET curve in report/figures/.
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
