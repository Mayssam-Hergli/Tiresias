"""Train M1 (BiGRU or small Transformer + CTC) on synthetic durations.

Purpose: pre-train on synthetic keying generated on the fly by the fist
         simulator (new random fists and texts every batch, never the real test
         keyers, see eval/splits.py), with augmentation that mimics the DSP
         front end: edge jitter, short noise blips in gaps, dropouts inside
         marks, merged short gaps. Validates on a fixed held-out set.
Owner:   Youssef

Inputs:  hyperparameters (CLI); no files needed.
Outputs: checkpoint (checkpoints/m1.pt, gitignored) with the model weights and
         config; validation CER printed during training.

CLI (from the repo root):
  python -m decoders.m1_bigru_ctc.train --steps 4000 --out checkpoints/m1.pt [--kind transformer]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common.morse import MARKS, indices_to_text, text_to_elements, text_to_indices
from decoders.m1_bigru_ctc.model import N_FEATURES, build_model, features
from eval.metrics import cer
from sim.fist import element_durations_ms, sample_fist
from sim.text import random_text


def augment(runs: list[tuple[bool, float]], rng: np.random.Generator) -> list[tuple[bool, float]]:
    """Front-end-like errors on exact durations; the target text stays the same."""
    out: list[tuple[bool, float]] = []
    for on, d in runs:
        d = max(d + rng.normal(0.0, 1.5), 3.0)               # edge jitter of a 5 ms-frame detector
        if not on and d > 200 and rng.random() < 0.02:        # noise blip inside a long gap
            cut = rng.uniform(0.2, 0.7) * d
            blip = rng.uniform(8.0, 25.0)
            out += [(False, cut), (True, blip), (False, max(d - cut - blip, 3.0))]
        elif on and d > 80 and rng.random() < 0.01:            # dropout inside a long mark
            cut = rng.uniform(0.3, 0.7) * d
            out += [(True, cut), (False, rng.uniform(8.0, 15.0)), (True, max(d - cut, 3.0))]
        else:
            out.append((on, d))
    merged: list[tuple[bool, float]] = []                      # gaps too short to resolve vanish
    for on, d in out:
        if merged and merged[-1][0] == on:
            merged[-1] = (on, merged[-1][1] + d)
        elif not on and d < 10.0 and merged and rng.random() < 0.5:
            merged[-1] = (True, merged[-1][1] + d)
        else:
            merged.append((on, d))
    return merged


def sample_sequence(rng: np.random.Generator, augmented: bool = True) -> tuple[np.ndarray, list[int], str]:
    """One synthetic training example: (features (T, 3), target indices, text)."""
    fist = sample_fist(rng)
    text = random_text(rng, target_units=float(rng.uniform(80, 500)))
    elements = text_to_elements(text)
    durations = element_durations_ms(elements, fist, rng)  # same keying model as sim.fist.simulate_keying
    runs = [(False, float(rng.uniform(100, 1500)))] + [(e in MARKS, float(d)) for e, d in zip(elements, durations)]
    runs.append((False, float(rng.uniform(800, 3000))))
    if augmented:
        runs = augment(runs, rng)
    return features(runs), text_to_indices(text), text


class SyntheticDurations(torch.utils.data.IterableDataset):
    """Endless synthetic examples; each DataLoader worker draws from its own seeded generator."""

    def __init__(self, seed: int, augmented: bool = True) -> None:
        super().__init__()
        self.seed, self.augmented = seed, augmented

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        while True:
            yield sample_sequence(rng, self.augmented)


def collate(items):
    """(x [B, T, 3], lengths, concatenated targets, target lengths, texts) for nn.CTCLoss."""
    lengths = torch.tensor([len(f) for f, _, _ in items])
    x = torch.zeros(len(items), int(lengths.max()), N_FEATURES)
    for i, (f, _, _) in enumerate(items):
        x[i, : len(f)] = torch.from_numpy(f)
    targets = torch.tensor([t for _, target, _ in items for t in target], dtype=torch.long)
    target_lengths = torch.tensor([len(target) for _, target, _ in items])
    return x, lengths, targets, target_lengths, [text for _, _, text in items]


def make_batch(rng: np.random.Generator, size: int, augmented: bool = True):
    return collate([sample_sequence(rng, augmented) for _ in range(size)])


def greedy_texts(log_probs: torch.Tensor, lengths: torch.Tensor) -> list[str]:
    best = log_probs.argmax(-1).transpose(0, 1).cpu().numpy()  # (batch, time)
    texts = []
    for path, n in zip(best, lengths.tolist()):
        path = path[:n]
        keep = np.concatenate([[True], path[1:] != path[:-1]]) & (path != 0)
        texts.append(indices_to_text(path[keep].tolist()))
    return texts


def evaluate(model: nn.Module, batch, device: torch.device) -> float:
    x, lengths, _, _, texts = batch
    model.eval()
    with torch.no_grad():
        hyp = greedy_texts(model(x.to(device), lengths.to(device)), lengths)
    model.train()
    return float(np.mean([cer(t, h) for t, h in zip(texts, hyp)]))


def train(out_path: Path = Path("checkpoints/m1.pt"), kind: str = "bigru", steps: int = 4000,
          batch_size: int = 64, lr: float = 3e-3, seed: int = 0, hidden: int = 128,
          eval_every: int = 500, device: str | None = None, workers: int = 4, echo=print) -> dict:
    """Train and save; returns the checkpoint dict (weights + config + final validation CER)."""
    torch.manual_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    loader = torch.utils.data.DataLoader(SyntheticDurations(seed), batch_size=batch_size, collate_fn=collate,
                                         num_workers=workers, persistent_workers=workers > 0)
    batches = iter(loader)
    config = {"kind": kind, "hidden": hidden} if kind == "bigru" else {"kind": kind, "d_model": hidden}
    model = build_model(**config).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    val_clean = make_batch(np.random.default_rng(10_000 + seed), 256, augmented=False)
    val_aug = make_batch(np.random.default_rng(20_000 + seed), 256, augmented=True)
    started, val = time.perf_counter(), {}
    for step in range(1, steps + 1):
        x, lengths, targets, target_lengths, _ = next(batches)
        log_probs = model(x.to(dev), lengths.to(dev))
        loss = ctc(log_probs, targets.to(dev), lengths.to(dev), target_lengths.to(dev))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        schedule.step()
        if step % eval_every == 0 or step == steps:
            val = {"clean": evaluate(model, val_clean, dev), "augmented": evaluate(model, val_aug, dev)}
            echo(f"step {step:5d}  loss {loss.item():.3f}  val CER clean {val['clean']:.1%}  "
                 f"augmented {val['augmented']:.1%}  ({time.perf_counter() - started:.0f} s)")
    checkpoint = {"config": config, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                  "val_cer": val, "steps": steps, "seed": seed}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out_path)
    return checkpoint


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m decoders.m1_bigru_ctc.train")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/m1.pt"))
    parser.add_argument("--kind", default="bigru", choices=["bigru", "transformer"])
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4, help="data-generation processes")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    args = parser.parse_args(argv)
    checkpoint = train(args.out, args.kind, args.steps, args.batch_size, args.lr, args.seed, args.hidden,
                       device=args.device, workers=args.workers)
    print(f"saved {args.out}  final validation CER {checkpoint['val_cer']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
