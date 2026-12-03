"""E2: accuracy vs keying speed.

Purpose: CER vs WPM (5-40) at a comfortable 10 dB SNR, with a realistic
         fist (jitter, slow speed drift): does B1's speed tracking / M1 / M2
         follow fast and slow keyers, where B0's fixed 20 WPM cannot?
Owner:   Youssef

Inputs:  simulated sessions over a WPM grid, decoders.
Outputs: report/results/e2_speed.csv and report/figures/e2_speed.png.

CLI: python -m eval.e2_speed [--n 15] [--seed 0] [--decoders b0,b1,m1,m2]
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
WPM_GRID = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]


def make_session(point: dict, index: int, seed: int = 0):
    rng = np.random.default_rng([seed, index])
    fist = FistParams(wpm=point["wpm_nominal"], jitter=float(rng.uniform(0.05, 0.15)),
                      speed_drift=float(rng.uniform(0, 0.005)))
    channel = ChannelParams(tone_hz=float(rng.uniform(500, 1000)), snr_db=10.0, output_peak=0.5)
    return simulate_session(index, seed=seed + 2002, fist=fist, channel=channel)


def run(out_dir: Path = OUT_DIR, n: int = 15, seed: int = 0, decoders: tuple[str, ...] = DECODERS,
        results_dir: Path = RESULTS_DIR, echo=print) -> pd.DataFrame:
    echo(f"E2 speed: {len(WPM_GRID)} WPM points x {n} sessions")
    results = run_grid([{"wpm_nominal": w} for w in WPM_GRID], lambda p, i: make_session(p, i, seed), n,
                       load_decoders(decoders, echo), echo)
    results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / "e2_speed.csv", index=False)
    plot(results, out_dir / "e2_speed.png")
    return results


def plot(results: pd.DataFrame, out_path: Path) -> None:
    plot_lines(results, "wpm_nominal", "Keying speed (WPM)", "E2: character error rate vs speed (SNR 10 dB)", out_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.e2_speed")
    parser.add_argument("--n", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--decoders", default=",".join(DECODERS))
    args = parser.parse_args(argv)
    results = run(n=args.n, seed=args.seed, decoders=tuple(args.decoders.split(",")))
    print(summary(results, "wpm_nominal").map(lambda v: f"{v:.1%}").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
