"""Train the operator classifier (XGBoost) on fist features.

Purpose: learn which enrolled keyer produced a window of keying.
Owner:   Mayssam

Inputs:  windowed features from features.py; enrol/test split from
         eval/splits.py (first half of each recording enrols, second half tests).
Outputs: trained model file (gitignored), per-keyer metrics / confusion matrix.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def build_feature_table(sessions_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """-> (X features, y keyer_ids)."""
    raise NotImplementedError


def train_xgboost(X: pd.DataFrame, y: np.ndarray, seed: int = 0):
    raise NotImplementedError


def evaluate(model, X: pd.DataFrame, y: np.ndarray) -> dict:
    """Accuracy, confusion matrix on the test halves."""
    raise NotImplementedError


def main() -> None:
    # TODO: argparse
    raise NotImplementedError


if __name__ == "__main__":
    main()
