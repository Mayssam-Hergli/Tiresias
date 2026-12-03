"""Shared harness for experiments E1-E3: decoders on grids of simulated sessions.

Purpose: run B0, B1, M1 and M2 on the same simulated sessions and collect CER,
         so every experiment differs only in its grid. Each session goes through
         the DSP front end once (B0, B1, M1 share those durations); M2 gets the
         audio. CER is capped at 1 per session before averaging, so one runaway
         session (insertions) cannot dominate a mean. Decoders whose checkpoint
         is missing are skipped with a message.
Owner:   Youssef

Inputs:  grid points (dicts), a function point -> simulated session, decoder names.
Outputs: results DataFrame (one row per session x decoder), a line plot
         (mean CER per point, one line per decoder) in report/figures/.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common.formats import labels_text
from dsp.frontend import run_frontend
from eval.metrics import cer

DECODERS = ("b0", "b1", "m1", "m2")
COLORS = {"b0": "#257de0", "b1": "#f47230", "m1": "#00b894", "m2": "#f2a600"}  # categorical slots 1-4
LABELS = {"b0": "B0 fixed", "b1": "B1 adaptive", "m1": "M1 durations", "m2": "M2 spectrogram"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
B0_WPM = 20.0


def load_decoders(names: tuple[str, ...] = DECODERS, echo: Callable[[str], None] = print) -> dict[str, Callable]:
    """name -> function(audio, durations) -> text; models are loaded once."""
    decoders: dict[str, Callable] = {}
    for name in names:
        if name == "b0":
            from decoders import b0_threshold as b0
            decoders[name] = lambda audio, durations: b0.decode(durations, b0.init_state(wpm=B0_WPM))[0]
        elif name == "b1":
            from decoders import b1_adaptive as b1
            decoders[name] = lambda audio, durations: b1.decode(durations, b1.init_state())[0]
        elif name == "m1":
            from decoders.m1_bigru_ctc import infer as m1
            try:
                model = m1.load_model(m1.DEFAULT_CHECKPOINT)
            except FileNotFoundError as exc:
                echo(f"skipping m1: {exc}")
                continue
            decoders[name] = lambda audio, durations, m=model: m1.decode(durations, m1.M1State(model=m))[0]
        elif name == "m2":
            from decoders.m2_cnn_gru_ctc import infer as m2
            try:
                model = m2.load_model(m2.DEFAULT_CHECKPOINT)
            except FileNotFoundError as exc:
                echo(f"skipping m2: {exc}")
                continue
            decoders[name] = lambda audio, durations, m=model: m2.decode(audio, m2.M2State(model=m))[0]
        else:
            raise ValueError(f"unknown decoder {name!r}")
    return decoders


END_SILENCE_MS = 5000.0


def end_of_recording(durations: list[tuple[bool, float]]) -> list[tuple[bool, float]]:
    """Mark the end of an offline recording: final silence of at least 5 s.

    Files end with >= 1 s of silence (contract), which at slow speeds (< ~8 WPM) is
    shorter than a word gap: M1 then never commits its last word. Live, the front
    end's word-gap flush does this job.
    """
    if durations and not durations[-1][0]:
        return durations[:-1] + [(False, max(durations[-1][1], END_SILENCE_MS))]
    return list(durations) + [(False, END_SILENCE_MS)]


def run_grid(points: list[dict[str, Any]], make_session: Callable[[dict[str, Any], int], Any],
             n_per_point: int, decoders: dict[str, Callable], echo: Callable[[str], None] = print) -> pd.DataFrame:
    """Every decoder on n_per_point sessions per grid point -> one row per (session, decoder)."""
    rows = []
    for p, point in enumerate(points):
        for i in range(n_per_point):
            session = make_session(point, p * 1000 + i)
            reference = labels_text(session.labels)
            durations = end_of_recording(run_frontend(session.audio, with_spectrogram=False).durations)
            for name, decode in decoders.items():
                hypothesis = decode(session.audio, durations)
                rows.append({**point, "session": i, "decoder": name, "cer": min(cer(reference, hypothesis), 1.0),
                             "wpm": session.meta["fist"]["wpm"], "reference": reference,
                             "hypothesis": hypothesis.strip()})
        echo(f"  {point}: " + ", ".join(
            f"{name} {np.mean([r['cer'] for r in rows[-n_per_point * len(decoders):] if r['decoder'] == name]):.0%}"
            for name in decoders))
    return pd.DataFrame(rows)


def plot_lines(results: pd.DataFrame, x: str, x_label: str, title: str, out_path: Path,
               x_order: list | None = None, x_ticklabels: list[str] | None = None) -> None:
    """Mean CER per grid point, one line per decoder (legend + labels at the line ends)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.8))
    xs = x_order or sorted(results[x].unique())
    positions = np.arange(len(xs)) if x_ticklabels else np.array(xs, dtype=float)
    ends = []
    for name in [d for d in DECODERS if d in set(results["decoder"])]:
        means = [results[(results.decoder == name) & (results[x] == v)]["cer"].mean() for v in xs]
        ax.plot(positions, np.array(means) * 100, color=COLORS[name], linewidth=2, marker="o", markersize=6,
                label=LABELS[name])
        ends.append((means[-1] * 100, name))
    placed: list[float] = []
    for y, name in sorted(ends):  # direct labels only where they do not collide (the legend has them all)
        if all(abs(y - other) >= 6.0 for other in placed):
            ax.annotate(LABELS[name], (positions[-1], y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK_2)
            placed.append(y)
    if x_ticklabels:
        ax.set_xticks(positions, x_ticklabels)
    ax.set_ylim(-2, 102)
    ax.set_ylabel("Character error rate (%)")
    ax.set_xlabel(x_label)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=4)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def summary(results: pd.DataFrame, x: str) -> pd.DataFrame:
    """Mean CER table: grid point x decoder (for the report)."""
    return results.pivot_table(index=x, columns="decoder", values="cer", aggfunc="mean")
