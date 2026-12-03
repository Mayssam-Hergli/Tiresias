"""t-SNE plot of fist features.

Purpose: show visually how keyers spread in feature space.
         ILLUSTRATION ONLY: with ~10 keyers a t-SNE picture is not evidence; draw
         no conclusions from it. Claims go through eval/e6_identification.py
         (accuracy, EER).
Owner:   Mayssam (built by Youssef)

Inputs:  feature table X and keyer IDs y.
Outputs: 2-D embedding (np.ndarray) and a figure in report/figures/. Points are
         one neutral colour and each keyer is named at its centroid, so
         identity never rests on telling 10 colours apart.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

from operator_id.features import FEATURE_NAMES  # noqa: E402

POINT, INK, INK_2, AXIS = "#257de0", "#191919", "#666666", "#c2c2c2"


def embed(X: pd.DataFrame, perplexity: float = 30.0, seed: int = 0) -> np.ndarray:
    """Note: perplexity must be < number of samples (it is lowered automatically)."""
    values = X[FEATURE_NAMES].to_numpy(dtype=float)
    values = np.where(np.isnan(values), np.nanmedian(values, axis=0), values)
    values = (values - values.mean(0)) / (values.std(0) + 1e-9)
    perplexity = min(perplexity, max(2.0, (len(values) - 1) / 3))
    return TSNE(n_components=2, perplexity=perplexity, random_state=seed, init="pca").fit_transform(values)


def plot_tsne(emb: np.ndarray, y: np.ndarray, out_path: Path = Path("report/figures/tsne_fist.png")) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(emb[:, 0], emb[:, 1], s=12, color=POINT, alpha=0.45, linewidths=0)
    for keyer in sorted(set(y)):
        centre = emb[np.asarray(y) == keyer].mean(axis=0)
        ax.annotate(keyer, centre, ha="center", va="center", fontsize=9, color=INK,
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": AXIS, "lw": 0.6})
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(AXIS)
    ax.set_title("Fist features, t-SNE (illustration only)", fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
