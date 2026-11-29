"""t-SNE plot of fist features.

Purpose: show visually how keyers spread in feature space.
         ILLUSTRATION ONLY: with ~10 keyers a t-SNE picture is not evidence; draw
         no conclusions from it. Claims go through eval/e6_identification.py
         (accuracy, EER).
Owner:   Mayssam

Inputs:  feature table X and keyer IDs y.
Outputs: 2-D embedding (np.ndarray) and a figure in report/figures/.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def embed(X: pd.DataFrame, perplexity: float = 30.0, seed: int = 0) -> np.ndarray:
    """Note: perplexity must be < number of samples."""
    raise NotImplementedError


def plot_tsne(emb: np.ndarray, y: np.ndarray, out_path: Path = Path("report/figures/tsne_fist.png")) -> None:
    raise NotImplementedError
