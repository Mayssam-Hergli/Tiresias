"""E3: robustness to interference.

Purpose: CER with interfering signals at 10 dB SNR: a second Morse signal at a
         nearby pitch (signal-to-interferer ratio 20 -> 0 dB, offset 60-150 Hz),
         and the other channel impairments one at a time (echo, fading, clicks).
Owner:   Youssef

Inputs:  simulated sessions per interference condition, decoders.
Outputs: report/results/e3_interference.csv and report/figures/e3_interference.png.

CLI: python -m eval.e3_interference [--n 15] [--seed 0] [--decoders b0,b1,m1,m2]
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
CONDITIONS = ["none", "SIR 20 dB", "SIR 10 dB", "SIR 6 dB", "SIR 3 dB", "SIR 0 dB", "echo", "fading", "clicks"]


def channel_for(condition: str, rng: np.random.Generator) -> ChannelParams:
    base = {"tone_hz": float(rng.uniform(500, 1000)), "snr_db": 10.0, "output_peak": 0.5}
    if condition.startswith("SIR"):
        sir = float(condition.split()[1])
        offset = float(rng.choice([-1, 1]) * rng.uniform(60, 150))
        return ChannelParams(**base, interferer={"offset_hz": offset, "sir_db": sir})
    if condition == "echo":
        return ChannelParams(**base, echo={"rt60_s": float(rng.uniform(0.2, 0.5)), "drr_db": float(rng.uniform(3, 10))})
    if condition == "fading":
        return ChannelParams(**base, fading={"depth_db": float(rng.uniform(10, 20)), "rate_hz": float(rng.uniform(0.1, 0.5))})
    if condition == "clicks":
        return ChannelParams(**base, clicks={"rate_hz": float(rng.uniform(1, 5)), "level_db": float(rng.uniform(5, 15))})
    return ChannelParams(**base)


def make_session(point: dict, index: int, seed: int = 0):
    rng = np.random.default_rng([seed, index])
    fist = FistParams(wpm=float(rng.uniform(15, 25)), jitter=float(rng.uniform(0.05, 0.15)))
    return simulate_session(index, seed=seed + 3003, fist=fist, channel=channel_for(point["condition"], rng))


def run(out_dir: Path = OUT_DIR, n: int = 15, seed: int = 0, decoders: tuple[str, ...] = DECODERS,
        results_dir: Path = RESULTS_DIR, conditions: list[str] = CONDITIONS, echo=print) -> pd.DataFrame:
    echo(f"E3 interference: {len(conditions)} conditions x {n} sessions")
    results = run_grid([{"condition": c} for c in conditions], lambda p, i: make_session(p, i, seed), n,
                       load_decoders(decoders, echo), echo)
    results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / "e3_interference.csv", index=False)
    plot(results, out_dir / "e3_interference.png", conditions)
    return results


def plot(results: pd.DataFrame, out_path: Path, conditions: list[str] = CONDITIONS) -> None:
    shown = [c for c in conditions if c in set(results["condition"])]
    plot_lines(results, "condition", "Condition (SNR 10 dB)", "E3: character error rate vs interference",
               out_path, x_order=shown, x_ticklabels=shown)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.e3_interference")
    parser.add_argument("--n", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--decoders", default=",".join(DECODERS))
    args = parser.parse_args(argv)
    results = run(n=args.n, seed=args.seed, decoders=tuple(args.decoders.split(",")))
    print(summary(results, "condition").reindex(CONDITIONS).map(lambda v: f"{v:.1%}").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
