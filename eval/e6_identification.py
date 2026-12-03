"""E6: operator identification.

Purpose: identification accuracy (first half enrols, second half tests) and
         unknown-operator EER (each keyer in turn is the unknown), per
         eval/splits.py and operator_id/. Runs on the real aligned sessions,
         or on a simulated population with --simulate N until they exist.
Owner:   Youssef

Inputs:  recorded sessions + aligned labels (or a simulated population).
Outputs: report/results/e6_identification.json (accuracy, EER, threshold),
         report/results/e6_confusion.csv, report/figures/e6_tsne.png
         (illustration only).

CLI: python -m eval.e6_identification [--root data] [--simulate 10]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from operator_id import train as op
from operator_id.tsne import embed, plot_tsne

RESULTS_DIR = Path("report/results")
OUT_DIR = Path("report/figures")


def run(root: Path = Path("data"), simulate: int = 0, seed: int = 0, results_dir: Path = RESULTS_DIR,
        out_dir: Path = OUT_DIR, echo=print) -> dict:
    sessions = op.simulate_keyers(simulate, seed=seed) if simulate else op.sessions_from_root(root)
    keyers = sorted({k for k, _ in sessions})
    if len(keyers) < 2:
        raise ValueError(f"need sessions from at least two keyers in {root} (or use --simulate N)")
    model = op.fit_operator_model(sessions, seed)
    table = op.build_feature_table(sessions)
    test = table[table.half == "test"]
    confusion = op.evaluate(model, test, test["keyer"].to_numpy())["confusion"]
    metrics = {"source": f"simulated x{simulate}" if simulate else str(root), "keyers": keyers,
               "accuracy": model.metrics["accuracy"], "eer": model.metrics["eer"], "threshold": model.threshold,
               "test_windows": model.metrics["n_test_windows"]}
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "e6_identification.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    confusion.to_csv(results_dir / "e6_confusion.csv")
    plot_tsne(embed(table), table["keyer"].to_numpy(), out_dir / "e6_tsne.png")
    echo(f"E6: {len(keyers)} keyers, accuracy {metrics['accuracy']:.1%}, unknown EER {metrics['eer']:.1%}")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.e6_identification")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--simulate", type=int, default=0, help="use N simulated keyers instead of real data")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    run(args.root, args.simulate, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
