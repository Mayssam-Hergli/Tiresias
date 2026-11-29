"""Generate a synthetic dataset into data/synthetic/.

Purpose: batch-produce simulated sessions with the same files as real ones so
         every downstream tool can read them unchanged.
Owner:   Youssef

Inputs:  number of sessions, text corpus, random seed, SNR / reverb ranges.
Outputs: data/synthetic/{keyer_id}_{session_id}_{condition}.wav / .csv / .json
         plus the aligned labels CSV (see docs/data_format.md).
"""
from __future__ import annotations

from pathlib import Path


def generate_dataset(n_sessions: int, out_dir: Path = Path("data/synthetic"), seed: int = 0) -> None:
    raise NotImplementedError


def main() -> None:
    """CLI: python -m sim.generate --n 1000 --seed 0"""
    # TODO: argparse
    raise NotImplementedError


if __name__ == "__main__":
    main()
