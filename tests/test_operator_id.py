"""Tests for operator identification: fist features, EER, unknown flag, XGBoost model, identify().

Measured on a simulated population (10 keyers x 4 sessions, seed 1): ~97 % test-window accuracy,
1.8 % unknown-keyer EER with the distance score (17 % with XGBoost probabilities). Simulated fists
are probably more distinct than real people.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import operator_id
from common.morse import MARKS
from dsp.frontend import run_frontend
from eval.splits import enrol_test_halves
from operator_id import eer, features, train, tsne, unknown
from sim.fist import FistParams, sample_fist, simulate_keying
from sim.generate import ChannelParams, simulate_session
from sim.text import random_text


def runs_of(labels: pd.DataFrame) -> list[tuple[bool, float]]:
    return [(False, 800.0)] + [(e in MARKS, b - a) for e, a, b in labels.itertuples(index=False)] + [(False, 2000.0)]


def keying(fist: FistParams, units: float, seed: int) -> pd.DataFrame:
    """Keying sized in dot units (amount of keying), not seconds: a slow keyer gets as many elements."""
    rng = np.random.default_rng(seed)
    return simulate_keying(random_text(rng, units), fist, rng)


# ---------------------------------------------------------------- features

def test_classify_durations_recovers_the_elements() -> None:
    labels = keying(FistParams(wpm=22, jitter=0.1, gap_stretch_letter=1.4), 700, seed=0)
    elements = features.classify_durations(runs_of(labels))
    assert list(elements.element) == list(labels.element)
    assert features.classify_durations([(False, 100.0)]).empty


def test_features_of_textbook_keying() -> None:
    f = features.extract_fist_features(keying(FistParams(wpm=20), 1000, seed=1))
    assert f["wpm"] == pytest.approx(20.0, rel=1e-6) and f["dash_dot_ratio"] == pytest.approx(3.0)
    assert (f["gap_symbol_ratio"], f["gap_letter_ratio"], f["gap_word_ratio"]) == pytest.approx((1.0, 3.0, 7.0))
    assert f["dot_jitter"] == pytest.approx(0.0) and f["speed_drift"] == pytest.approx(0.0, abs=1e-9)


def test_features_see_a_personal_fist() -> None:
    fist = FistParams(wpm=27, dash_dot_ratio=3.6, jitter=0.15, gap_stretch_letter=1.5, gap_stretch_word=1.8)
    f = features.extract_fist_features(keying(fist, 2700, seed=2))
    assert f["wpm"] == pytest.approx(27, rel=0.05) and f["dash_dot_ratio"] == pytest.approx(3.6, rel=0.05)
    assert f["gap_letter_ratio"] == pytest.approx(4.5, rel=0.08) and f["gap_word_ratio"] == pytest.approx(12.6, rel=0.08)
    assert f["dot_jitter"] > 0.1


def test_windows() -> None:
    labels = keying(FistParams(wpm=20), 2000, seed=3)
    table = features.windowed_features(labels, 200, 50)
    assert list(table.columns) == features.FEATURE_NAMES and len(table) == 1 + (len(labels) - 200) // 50
    assert len(features.windowed_features(labels.iloc[:50], 200, 50)) == 1


# ---------------------------------------------------------------- EER and unknown flag

def test_equal_error_rate() -> None:
    assert eer.equal_error_rate(np.array([0.9, 0.95, 0.99]), np.array([0.2, 0.3]))[0] == 0.0
    rng = np.random.default_rng(0)
    same = rng.uniform(size=2000)
    assert eer.equal_error_rate(same[:1000], same[1000:])[0] == pytest.approx(0.5, abs=0.05)
    far, frr, thresholds = eer.det_curve(np.array([0.8]), np.array([0.3]))
    assert far[-1] == 0.0 and frr[0] == 0.0


def test_predict_with_unknown() -> None:
    proba = np.array([[0.9, 0.1], [0.55, 0.45]])
    assert unknown.predict_with_unknown(proba, ["K01", "K02"], 0.7) == ["K01", unknown.UNKNOWN]


# ---------------------------------------------------------------- model and identify()

@pytest.fixture(scope="module")
def population():
    rng = np.random.default_rng(5)
    fists = [sample_fist(rng) for _ in range(6)]
    sessions = [(f"K{k + 1:02d}", keying(fist, 2500, seed=100 * k + s)) for k, fist in enumerate(fists) for s in range(3)]
    return fists, sessions, train.fit_operator_model(sessions, seed=0)


def test_model_identifies_enrolled_keyers(population) -> None:
    _, _, model = population
    assert model.metrics["accuracy"] >= 0.9 and model.metrics["eer"] <= 0.1
    assert model.classes == [f"K{k:02d}" for k in range(1, 7)]


def test_identify_on_held_out_halves(population) -> None:
    _, sessions, model = population
    hits = 0
    for keyer, labels in sessions:
        _, test_half = enrol_test_halves(labels)
        name, confidence = operator_id.identify(runs_of(test_half), model)
        hits += name == keyer
        assert 0.0 <= confidence <= 1.0
    assert hits >= 0.8 * len(sessions)


def test_identify_through_the_front_end(population) -> None:
    fists, _, model = population
    s = simulate_session(0, seed=91, fist=fists[1], channel=ChannelParams(snr_db=10.0))
    assert operator_id.identify(run_frontend(s.audio, with_spectrogram=False).durations, model)[0] == "K02"


def test_identify_needs_enough_marks(population) -> None:
    assert operator_id.identify([(True, 60.0), (False, 60.0)], population[2]) == ("unknown", 0.0)


def test_save_load_and_cli(population, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    train.save_model(population[2], tmp_path / "m.pkl")
    assert train.load_model(tmp_path / "m.pkl").classes == population[2].classes
    with pytest.raises(FileNotFoundError, match="operator_id.train"):
        train.load_model(tmp_path / "missing.pkl")
    assert train.main(["--simulate", "3", "--out", str(tmp_path / "sim.pkl")]) == 0
    assert "3 keyers" in capsys.readouterr().out


def test_tsne_embedding_and_figure(population, tmp_path: Path) -> None:
    table = train.build_feature_table(population[1])
    emb = tsne.embed(table, perplexity=10)
    assert emb.shape == (len(table), 2)
    tsne.plot_tsne(emb, table["keyer"].to_numpy(), tmp_path / "tsne.png")
    assert (tmp_path / "tsne.png").stat().st_size > 10_000
