"""Tests for experiments E1-E3 and their harness (tiny grids, B0/B1 only: no checkpoints needed)."""
from __future__ import annotations

from pathlib import Path

import pytest

from eval import e1_noise, e2_speed, e3_interference, harness


def quiet(_: str) -> None:
    pass


def test_load_decoders_skips_missing_checkpoints(monkeypatch, tmp_path: Path) -> None:
    from decoders.m1_bigru_ctc import infer as m1
    monkeypatch.setattr(m1, "DEFAULT_CHECKPOINT", tmp_path / "none.pt")
    messages = []
    decoders = harness.load_decoders(("b0", "b1", "m1"), messages.append)
    assert set(decoders) == {"b0", "b1"} and "skipping m1" in messages[0]
    with pytest.raises(ValueError):
        harness.load_decoders(("b9",), quiet)


def test_e1_runs_and_b1_beats_noise_only_when_it_can(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(e1_noise, "SNR_GRID", [-15.0, 10.0])
    results = e1_noise.run(tmp_path / "fig", n=3, decoders=("b0", "b1"), results_dir=tmp_path / "res", echo=quiet)
    assert (tmp_path / "res" / "e1_noise.csv").exists() and (tmp_path / "fig" / "e1_noise.png").exists()
    assert len(results) == 2 * 3 * 2 and results["cer"].between(0, 1).all()
    table = harness.summary(results, "snr_db")
    assert table.loc[10.0, "b1"] < table.loc[-15.0, "b1"]          # noise hurts
    assert table.loc[10.0, "b1"] <= 0.1


def test_e2_and_e3_run(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(e2_speed, "WPM_GRID", [10.0, 30.0])
    r2 = e2_speed.run(tmp_path, n=2, decoders=("b1",), results_dir=tmp_path, echo=quiet)
    assert set(r2["wpm_nominal"]) == {10.0, 30.0} and (tmp_path / "e2_speed.png").exists()
    r3 = e3_interference.run(tmp_path, n=2, decoders=("b1",), results_dir=tmp_path, echo=quiet,
                             conditions=["none", "SIR 0 dB", "clicks"])
    assert list(dict.fromkeys(r3["condition"])) == ["none", "SIR 0 dB", "clicks"]
    assert (tmp_path / "e3_interference.png").stat().st_size > 10_000
