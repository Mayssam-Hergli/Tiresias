"""Plot a few simulated sessions: spectrogram, waveform and label overlay.

Purpose: eyeball check of the fist simulator and figures for the report: for N
         random sessions of a synthetic dataset, one PNG each with the
         spectrogram (contract framing: 20 ms Hann, 5 ms hop, FFT 256), the
         waveform with the labelled marks shaded, and a label lane (dots,
         dashes and the characters they spell).
Owner:   Youssef

Inputs:  a dataset root written by sim.generate (manifest.csv, raw/, aligned/).
Outputs: {out}/sim_example_{base}.png

CLI (from the repo root):
  python scripts/plot_examples.py --root data/synthetic --n 3 --seed 0 --out report/figures
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.signal import spectrogram  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as a script from anywhere
from common import formats  # noqa: E402
from common.morse import CODE_TO_CHAR, MARKS  # noqa: E402

# Reference data-viz palette (light mode): categorical slots 1-2, chrome and ink.
DOT_COLOR, DASH_COLOR = "#257de0", "#f47230"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SPECTRO_CMAP = LinearSegmentedColormap.from_list(  # one hue, light -> dark (sequential)
    "tiresias_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
FS = formats.SAMPLE_RATE


def style_axes(ax: plt.Axes) -> None:
    """Recessive chrome: solid hairline grid and axes, secondary ink for ticks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=8, length=3, width=0.6)
    ax.yaxis.label.set_color(INK_2)
    ax.xaxis.label.set_color(INK_2)


def characters(labels: pd.DataFrame) -> list[tuple[str, float, float]]:
    """(char, start_ms, end_ms) for each letter spelled by the labels."""
    out, code, start = [], "", None
    for element, t0, t1 in labels.itertuples(index=False):
        if element in MARKS:
            start = t0 if not code else start
            code += "." if element == "dot" else "-"
            end = t1
        elif element in ("gap_letter", "gap_word") and code:
            out.append((CODE_TO_CHAR.get(code, "?"), start, end))
            code = ""
    if code:
        out.append((CODE_TO_CHAR.get(code, "?"), start, end))
    return out


def plot_session(root: Path, row: pd.Series, out_dir: Path, window_s: float) -> Path:
    paths = formats.SessionPaths(root, row.base)
    audio, _ = formats.read_wav(paths.wav)
    labels = formats.read_labels(paths.labels)
    t_max = min(len(audio) / FS, window_s)
    audio = audio[: int(t_max * FS)]
    shown = labels[labels.t_start_ms < t_max * 1000]

    fig, (ax_spec, ax_wave, ax_lane) = plt.subplots(
        3, 1, figsize=(12, 6.4), sharex=True, gridspec_kw={"height_ratios": [3, 2, 0.8]})
    fig.patch.set_facecolor("#ffffff")

    freqs, times, power = spectrogram(audio, fs=FS, window="hann", nperseg=160, noverlap=120,
                                      nfft=256, mode="psd")
    db = 10 * np.log10(power + 1e-12)
    ax_spec.pcolormesh(times, freqs, db, cmap=SPECTRO_CMAP, shading="auto",
                       vmin=db.max() - 60, vmax=db.max(), rasterized=True)
    ax_spec.set_ylabel("Frequency (Hz)")
    ax_spec.set_ylim(0, 4000)

    t = np.arange(len(audio)) / FS
    marks = shown[shown.element.isin(MARKS)]
    for element, t0, t1 in marks.itertuples(index=False):
        color = DOT_COLOR if element == "dot" else DASH_COLOR
        ax_wave.axvspan(t0 / 1000, min(t1 / 1000, t_max), color=color, alpha=0.14, linewidth=0)
    ax_wave.plot(t, audio, color=INK_2, linewidth=0.5)
    peak = max(float(np.max(np.abs(audio))), 1e-3)
    ax_wave.set_ylim(-1.1 * peak, 1.1 * peak)
    ax_wave.set_ylabel("Amplitude")
    ax_wave.grid(axis="y", color=GRID, linewidth=0.6)

    for element, t0, t1 in marks.itertuples(index=False):
        color = DOT_COLOR if element == "dot" else DASH_COLOR
        ax_lane.barh(0, (min(t1 / 1000, t_max) - t0 / 1000), left=t0 / 1000, height=0.5,
                     color=color, linewidth=0)
    min_spacing_s = 0.012 * t_max  # about one 8 pt character on this axis
    last_centre = -np.inf
    for char, t0, t1 in characters(shown):  # left to right, skip a label only if it would collide
        centre = (t0 + t1) / 2000
        if centre < t_max and centre - last_centre >= min_spacing_s:
            ax_lane.text(centre, 0.55, char, ha="center", va="bottom", fontsize=8, color=INK)
            last_centre = centre
    ax_lane.set_ylim(-0.5, 1.4)
    ax_lane.set_yticks([])
    ax_lane.set_xlabel("Time (s)")
    ax_lane.set_xlim(0, t_max)
    fig.legend(handles=[Patch(color=DOT_COLOR, label="dot"), Patch(color=DASH_COLOR, label="dash")],
               loc="upper right", bbox_to_anchor=(0.99, 0.975), ncol=2, frameon=False,
               fontsize=9, labelcolor=INK_2, handlelength=1.2)
    for ax in (ax_spec, ax_wave, ax_lane):
        style_axes(ax)
    ax_lane.spines["left"].set_visible(False)

    snr = "no noise" if pd.isna(row.snr_db) else f"SNR {row.snr_db:+.1f} dB"
    fig.suptitle(f"{row.base}  ·  {row.wpm:.1f} WPM  ·  {row.waveform}  ·  {snr}  ·  "
                 f"impairments: {row.impairments.replace(';', ', ')}",
                 x=0.06, ha="left", fontsize=11, color=INK)
    text = row.text_keyed if len(row.text_keyed) <= 90 else row.text_keyed[:87] + "..."
    fig.text(0.06, 0.925, f"text: {text}   (first {t_max:.0f} s shown)", fontsize=9, color=INK_2)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.9, bottom=0.12, hspace=0.12)
    out = out_dir / f"sim_example_{row.base}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot random simulated sessions.")
    parser.add_argument("--root", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("report/figures"))
    parser.add_argument("--window-s", type=float, default=8.0, help="seconds shown per figure")
    args = parser.parse_args(argv)
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    manifest = formats.read_manifest(args.root / "manifest.csv")
    rng = np.random.default_rng(args.seed)
    picks = rng.choice(len(manifest), size=min(args.n, len(manifest)), replace=False)
    args.out.mkdir(parents=True, exist_ok=True)
    for i in sorted(picks):
        print(plot_session(args.root, manifest.iloc[i], args.out, args.window_s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
