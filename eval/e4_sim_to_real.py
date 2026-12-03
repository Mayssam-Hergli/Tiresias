"""E4: sim-to-real gap.

Purpose: models trained on synthetic data only: compare CER on synthetic
         sessions vs real keyers. Nothing is ever trained on real data, so every
         real keyer is effectively held out (eval/splits.py would only matter
         if a model were fine-tuned on real sessions).
Owner:   Youssef

Inputs:  trained checkpoints, data/synthetic (aligned) and data/ (aligned real
         recordings), cut into <= 20 s segments by the dataset loader.
Outputs: report/results/e4_sim_to_real.csv (one row per segment x decoder) and a
         table of mean CER per decoder for synthetic vs each real keyer.

CLI: python -m eval.e4_sim_to_real [--real data] [--synthetic data/synthetic] [--max-sim 100]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alignment.dataset import list_sessions, load_audio, load_labels, make_segments
from dsp.frontend import run_frontend
from eval.harness import DECODERS, end_of_recording, load_decoders
from eval.metrics import cer

RESULTS_DIR = Path("report/results")
SAMPLE_RATE = 8_000


def evaluate_root(root: Path, decoders: dict, source: str, max_sessions: int | None = None,
                  include_sim: bool = False) -> list[dict]:
    """Every decoder on every <= 20 s segment of the aligned sessions under root."""
    records = [r for r in list_sessions(root) if include_sim or not r.keyer_id.startswith("SIM")]
    rows = []
    for record in records[:max_sessions]:
        audio, labels = load_audio(record), load_labels(record)
        for seg in make_segments(record, labels, len(audio) / SAMPLE_RATE * 1000.0):
            if not seg.text:
                continue
            clip = audio[int(seg.start_ms * SAMPLE_RATE / 1000): int(seg.end_ms * SAMPLE_RATE / 1000)]
            durations = end_of_recording(run_frontend(clip, with_spectrogram=False).durations)
            for name, decode in decoders.items():
                rows.append({"source": source, "keyer": record.keyer_id, "base": record.base, "decoder": name,
                             "cer": min(cer(seg.text, decode(clip, durations)), 1.0), "chars": len(seg.text)})
    return rows


def run(real: Path = Path("data"), synthetic: Path = Path("data/synthetic"), max_sim: int = 100,
        decoders: tuple[str, ...] = DECODERS, results_dir: Path = RESULTS_DIR, echo=print) -> pd.DataFrame:
    loaded = load_decoders(decoders, echo)
    rows = evaluate_root(synthetic, loaded, "synthetic", max_sim, include_sim=True)
    rows += evaluate_root(real, loaded, "real")
    results = pd.DataFrame(rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_dir / "e4_sim_to_real.csv", index=False)
    has_real = len(results) > 0 and bool((results["source"] == "real").any())
    if not has_real:
        echo("no aligned real sessions yet: only the synthetic side was measured")
    return results


def table(results: pd.DataFrame) -> pd.DataFrame:
    """Mean CER: rows = synthetic + each real keyer + all real, columns = decoders."""
    by_keyer = results[results.source == "real"].pivot_table(index="keyer", columns="decoder", values="cer")
    rows = [results[results.source == "synthetic"].pivot_table(index="source", columns="decoder", values="cer")]
    if len(by_keyer):
        rows += [by_keyer, results[results.source == "real"].pivot_table(index="source", columns="decoder",
                                                                            values="cer").rename(index={"real": "all real"})]
    return pd.concat(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.e4_sim_to_real")
    parser.add_argument("--real", type=Path, default=Path("data"))
    parser.add_argument("--synthetic", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--max-sim", type=int, default=100, help="synthetic sessions to evaluate")
    parser.add_argument("--decoders", default=",".join(DECODERS))
    args = parser.parse_args(argv)
    results = run(args.real, args.synthetic, args.max_sim, tuple(args.decoders.split(",")))
    print(table(results).map(lambda v: f"{v:.1%}" if np.isfinite(v) else "-").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
