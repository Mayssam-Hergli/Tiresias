"""Train the operator classifier (XGBoost) on fist features.

Purpose: learn which enrolled keyer produced a window of keying, and calibrate
         the "unknown" threshold.
         - Windows from the first half of each recording enrol, the second
           half tests (eval/splits.py, cut at a word gap).
         - Unknown flag: XGBoost picks the keyer, but "is this anyone we know?"
           is scored by distance: exp(-mean robust z) of the window's features
           against the predicted keyer's enrolment windows (median / MAD).
           XGBoost's top probability is overconfident for impostors (EER 30 %
           vs 3.5 % for the distance on 6 simulated keyers; 17 % vs 1.8 % on 10).
           Each keyer in turn is left out of training; enrolled keyers' test
           windows (genuine) vs its test windows (impostor) give the EER threshold.
         Until the real recordings exist, --simulate builds a synthetic keyer
         population (several sessions per fist, with day-to-day variation).
Owner:   Mayssam (built by Youssef)

Inputs:  aligned sessions (alignment.dataset.list_sessions), or --simulate N.
Outputs: OperatorModel pickle (checkpoints/operator_id.pkl, gitignored),
         accuracy and EER printed.

CLI (from the repo root):
  python -m operator_id.train --root data --out checkpoints/operator_id.pkl
  python -m operator_id.train --simulate 10 --out checkpoints/operator_id_sim.pkl
"""
from __future__ import annotations

import argparse
import pickle
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from alignment.dataset import list_sessions, load_labels
from eval.splits import enrol_test_halves, unknown_operator_rounds
from operator_id.eer import equal_error_rate
from operator_id.features import FEATURE_NAMES, windowed_features
from sim.fist import sample_fist, simulate_keying
from sim.text import random_text

WINDOW, HOP = 200, 50


@dataclass
class OperatorModel:
    classifier: Any
    classes: list[str]
    threshold: float                       # known-score below this -> "unknown"
    class_stats: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # median, scale
    feature_names: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    metrics: dict[str, float] = field(default_factory=dict)


def class_statistics(table: pd.DataFrame, keyers: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per keyer: feature medians and robust scales (MAD x 1.4826, floored at 10 % of the
    population's MAD so a very regular keyer does not get a zero scale)."""
    values = table[FEATURE_NAMES].to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN features (e.g. no word gaps) are fine
        floor = np.nan_to_num(np.nanmedian(np.abs(values - np.nanmedian(values, 0)), 0) * 0.1, nan=1.0) + 1e-6
        stats = {}
        for keyer in keyers:
            v = table.loc[table.keyer == keyer, FEATURE_NAMES].to_numpy(float)
            median = np.nanmedian(v, 0)
            stats[keyer] = (median, np.maximum(np.nanmedian(np.abs(v - median), 0) * 1.4826, floor))
    return stats


def known_scores(values: np.ndarray, predicted: list[str],
                 stats: dict[str, tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """exp(-mean clipped |z|) of each row against its predicted keyer: ~1 for the keyer's own
    windows, small for someone else's."""
    scores = np.empty(len(values))
    for i, (row, keyer) in enumerate(zip(np.atleast_2d(values), predicted)):
        median, scale = stats[keyer]
        z = np.minimum(np.abs(row - median) / scale, 10.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            d = np.nanmean(z)
        scores[i] = float(np.exp(-d)) if np.isfinite(d) else 0.0
    return scores


def simulate_keyers(n_keyers: int, sessions: int = 4, seconds: float = 120.0,
                    seed: int = 0) -> list[tuple[str, pd.DataFrame]]:
    """(keyer_id, labels) for a synthetic population: one fist per keyer, several sessions each,
    each session with a small day-to-day speed change (+/- 5 %)."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_keyers):
        fist = sample_fist(rng)
        for _ in range(sessions):
            day = replace(fist, wpm=fist.wpm * float(rng.uniform(0.95, 1.05)))
            text = random_text(rng, target_units=seconds * day.wpm / 1.2)
            out.append((f"K{k + 1:02d}", simulate_keying(text, day, rng)))
    return out


def sessions_from_root(root: Path) -> list[tuple[str, pd.DataFrame]]:
    """(keyer_id, labels) of every aligned real session (simulated keyers excluded)."""
    return [(r.keyer_id, load_labels(r)) for r in list_sessions(root) if not r.keyer_id.startswith("SIM")]


def build_feature_table(sessions: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """One row per window: features + keyer + half ('enrol' / 'test')."""
    tables = []
    for keyer, labels in sessions:
        for half, part in zip(("enrol", "test"), enrol_test_halves(labels)):
            table = windowed_features(part, WINDOW, HOP)
            tables.append(table.assign(keyer=keyer, half=half))
    return pd.concat(tables, ignore_index=True)


def train_xgboost(X: pd.DataFrame, y: np.ndarray, seed: int = 0) -> tuple[XGBClassifier, list[str]]:
    classes = sorted(set(y))
    model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.9,
                          tree_method="hist", random_state=seed, n_jobs=4)
    model.fit(X[FEATURE_NAMES].to_numpy(), np.array([classes.index(c) for c in y]))
    return model, classes


def score_windows(classifier: XGBClassifier, classes: list[str], stats, X: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """(predicted keyer, known-score) for each window."""
    values = X[FEATURE_NAMES].to_numpy(float)
    predicted = [classes[k] for k in classifier.predict_proba(values).argmax(axis=1)]
    return predicted, known_scores(values, predicted, stats)


def calibrate(table: pd.DataFrame, seed: int = 0) -> tuple[float, float]:
    """(EER, threshold) from leave-one-keyer-out unknown-operator rounds."""
    genuine, impostor = [], []
    test = table[table.half == "test"]
    for unknown, enrolled in unknown_operator_rounds(list(table["keyer"])):
        train = table[(table.half == "enrol") & table.keyer.isin(enrolled)]
        classifier, classes = train_xgboost(train, train["keyer"].to_numpy(), seed)
        stats = class_statistics(train, classes)
        genuine.append(score_windows(classifier, classes, stats, test[test.keyer.isin(enrolled)])[1])
        impostor.append(score_windows(classifier, classes, stats, test[test.keyer == unknown])[1])
    return equal_error_rate(np.concatenate(genuine), np.concatenate(impostor))


def evaluate(model: OperatorModel, X: pd.DataFrame, y: np.ndarray) -> dict:
    """Accuracy and confusion matrix on test windows (no unknown flag)."""
    pred = np.array(model.classes)[model.classifier.predict_proba(X[FEATURE_NAMES].to_numpy()).argmax(1)]
    confusion = pd.crosstab(pd.Series(y, name="true"), pd.Series(pred, name="predicted"))
    return {"accuracy": float(np.mean(pred == y)), "confusion": confusion}


def fit_operator_model(sessions: list[tuple[str, pd.DataFrame]], seed: int = 0) -> OperatorModel:
    table = build_feature_table(sessions)
    enrol = table[table.half == "enrol"]
    classifier, classes = train_xgboost(enrol, enrol["keyer"].to_numpy(), seed)
    eer, threshold = calibrate(table, seed)
    model = OperatorModel(classifier, classes, threshold, class_statistics(enrol, classes))
    test = table[table.half == "test"]
    model.metrics = {"accuracy": evaluate(model, test, test["keyer"].to_numpy())["accuracy"], "eer": eer,
                     "n_keyers": len(classes), "n_test_windows": len(test)}
    return model


def save_model(model: OperatorModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path: Path) -> OperatorModel:
    """Only load model files you made yourself (pickle runs code)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: train it with python -m operator_id.train --out {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m operator_id.train")
    parser.add_argument("--root", type=Path, default=Path("data"), help="data root with aligned real sessions")
    parser.add_argument("--simulate", type=int, default=0, help="use N synthetic keyers instead of real data")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/operator_id.pkl"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    sessions = simulate_keyers(args.simulate, seed=args.seed) if args.simulate else sessions_from_root(args.root)
    if len({k for k, _ in sessions}) < 2:
        parser.error("need sessions from at least two keyers")
    model = fit_operator_model(sessions, args.seed)
    save_model(model, args.out)
    m = model.metrics
    print(f"saved {args.out}: {m['n_keyers']} keyers, test accuracy {m['accuracy']:.1%} on "
          f"{m['n_test_windows']} windows, unknown-keyer EER {m['eer']:.1%} (threshold {model.threshold:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
