"""Train M2 (streaming CNN + GRU + CTC) on synthetic spectrograms.

Purpose: pre-train on the simulated audio in data/synthetic (every impairment,
         -15..+20 dB), validating on held-out simulated keyers; real recordings
         are only for evaluation (eval/splits.py).
Owner:   Youssef

Inputs:  dataset from alignment/dataset.py (mode='spectrogram', segments of
         at most 10 s of keying), hyperparameters.
Outputs: checkpoint (checkpoints/m2.pt, gitignored) with weights, config,
         parameter count (< 1M) and validation CER.

CLI (from the repo root, after python -m sim.generate --n 4000 --out data/synthetic):
  python -m decoders.m2_cnn_gru_ctc.train --steps 8000 --out checkpoints/m2.pt
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from alignment.dataset import MorseDataset, collate_ctc, list_sessions
from common.morse import indices_to_text
from decoders.m2_cnn_gru_ctc.model import MAX_PARAMS, CNNGRUCTC, count_parameters, normalize
from eval.metrics import cer
from eval.splits import train_val_split


def greedy_texts(log_probs: torch.Tensor, lengths: torch.Tensor) -> list[str]:
    best = log_probs.argmax(-1).transpose(0, 1).cpu().numpy()
    texts = []
    for path, n in zip(best, lengths.tolist()):
        path = path[:n]
        keep = np.concatenate([[True], path[1:] != path[:-1]]) & (path != 0)
        texts.append(indices_to_text(path[keep].tolist()).strip())
    return texts


def evaluate(model: nn.Module, loader, device: torch.device, max_batches: int = 20) -> float:
    model.eval()
    errors = []
    with torch.no_grad():
        for i, (x, targets, lengths, target_lengths) in enumerate(loader):
            if i >= max_batches:
                break
            log_probs, _ = model(x.to(device))
            refs = torch.split(targets, target_lengths.tolist())
            for ref, hyp in zip(refs, greedy_texts(log_probs, lengths)):
                errors.append(cer(indices_to_text(ref.tolist()), hyp))
    model.train()
    return float(np.mean(errors)) if errors else float("nan")


def train(data_dir: Path = Path("data/synthetic"), out_path: Path = Path("checkpoints/m2.pt"),
          steps: int = 8000, batch_size: int = 16, lr: float = 1e-3, seed: int = 0, hidden: int = 192,
          max_segment_s: float = 10.0, eval_every: int = 1000, workers: int = 4,
          device: str | None = None, init: Path | None = None, echo=print) -> dict:
    """Train on data_dir's sessions and save; returns the checkpoint dict.

    init: start from the weights of an earlier checkpoint (continue training).
    """
    torch.manual_seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    records = list_sessions(data_dir)
    if not records:
        raise FileNotFoundError(f"no labelled sessions in {data_dir}: run python -m sim.generate first")
    train_records, val_records = train_val_split(records, 0.05, seed)
    make = lambda recs: MorseDataset(recs, mode="spectrogram", max_segment_s=max_segment_s,  # noqa: E731
                                     transform=normalize, cache_features=False)
    train_loader = torch.utils.data.DataLoader(make(train_records), batch_size=batch_size, shuffle=True,
                                               collate_fn=collate_ctc, num_workers=workers,
                                               persistent_workers=workers > 0, drop_last=True)
    val_loader = torch.utils.data.DataLoader(make(val_records), batch_size=batch_size, collate_fn=collate_ctc)
    config = {"hidden": hidden}
    model = CNNGRUCTC(**config)
    if init is not None:
        model.load_state_dict(torch.load(init, map_location="cpu")["state_dict"])
    model = model.to(dev)
    n_params = count_parameters(model)
    if n_params >= MAX_PARAMS:
        raise ValueError(f"M2 has {n_params} parameters, the limit is {MAX_PARAMS}")
    echo(f"M2: {n_params} parameters, {len(train_loader.dataset)} training segments, "
         f"{len(val_loader.dataset)} validation segments, device {dev}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    step, started, val_cer = 0, time.perf_counter(), float("nan")
    while step < steps:
        for x, targets, lengths, target_lengths in train_loader:
            log_probs, _ = model(x.to(dev))
            loss = ctc(log_probs, targets.to(dev), lengths.to(dev), target_lengths.to(dev))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            schedule.step()
            step += 1
            if step % eval_every == 0 or step == steps:
                val_cer = evaluate(model, val_loader, dev)
                echo(f"step {step:5d}  loss {loss.item():.3f}  val CER {val_cer:.1%}  "
                     f"({time.perf_counter() - started:.0f} s)")
            if step >= steps:
                break
    checkpoint = {"config": config, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                  "val_cer": val_cer, "n_params": n_params, "steps": steps, "seed": seed}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out_path)
    return checkpoint


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m decoders.m2_cnn_gru_ctc.train")
    parser.add_argument("--data", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/m2.pt"))
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--init", type=Path, help="continue from this checkpoint's weights")
    args = parser.parse_args(argv)
    checkpoint = train(args.data, args.out, args.steps, args.batch_size, args.lr, args.seed, args.hidden,
                       workers=args.workers, device=args.device, init=args.init, echo=lambda m: print(m, flush=True))
    print(f"saved {args.out}  ({checkpoint['n_params']} parameters)  final validation CER {checkpoint['val_cer']:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
