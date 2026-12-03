"""E1: accuracy vs noise (SNR), down to below audible.

Purpose: CER of B0, B1, M1, M2 as white-noise SNR drops (contract definition,
         -15..+20 dB), on simulated keyers near 20 WPM (B0's assumed speed) so
         noise is the only thing that changes.
Owner:   Youssef

Inputs:  simulated sessions (sim.generate.simulate_session) per SNR point, decoders.
Outputs: report/results/e1_noise.csv and report/figures/e1_noise.png.

CLI: python -m eval.e1_noise [--n 15] [--seed 0] [--decoders b0,b1,m1,m2]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eval.harness import DECODERS, load_decoders, plot_lines, run_grid, summary
from sim.fist import FistParams
from sim.generate import ChannelParams, simulate_session

OUT_DIR = Path("report/figures")
RESULTS_DIR = Path("report/results")
SNR_GRID = [-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 20.0]


def make_session(point: dict, index: int, seed: int = 0):
    rng = np.random.default_rng([seed, index])
    fist = FistParams(wpm=float(rng.uniform(18, 22)), jitter=float(rng.uniform(0, 0.1)))
    channel = ChannelParams(tone_hz=float(rng.uniform(500, 1000)), snr_db=point["snr_db"], output_peak=0.5)
    return simulate_session(index, seed=seed + 1001, fist=fist, channel=channel)


def run(out_dir: Path = OUT_DIR, n: int = 15, seed: int = 0, decoders: tuple[str, ...] = DECODERS,
        results_dir: Path = RESULTS_DIR, echo=print) -> pd.DataFrame:
    echo(f"E1 noise: {len(SNR_GRID)} SNR points x {n} sessions")
    results = run_grid([{"snr_db": s} for s in SNR_GRID], lambda p, i: make_session(p, i, seed), n,
                       load_decoders(decoders, echo), echo)
    results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / "e1_noise.csv", index=False)
    plot(results, out_dir / "e1_noise.png")
    return results


def plot(results: pd.DataFrame, out_path: Path) -> None:
    plot_lines(results, "snr_db", "SNR (dB, full 0-4 kHz band)", "E1: character error rate vs noise", out_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.e1_noise")
    parser.add_argument("--n", type=int, default=15, help="sessions per SNR point")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--decoders", default=",".join(DECODERS))
    args = parser.parse_args(argv)
    results = run(n=args.n, seed=args.seed, decoders=tuple(args.decoders.split(",")))
    print(summary(results, "snr_db").map(lambda v: f"{v:.1%}").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
