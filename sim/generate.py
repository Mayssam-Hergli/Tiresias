"""Generate a synthetic dataset (fist simulator v1).

Purpose: batch-produce simulated sessions with the same files as real ones,
         so every downstream tool reads them unchanged. Each session has its
         own random fist (sampled once, constant within the file), text,
         tone and channel; session i is fully determined by (seed, i), so the
         output does not depend on the number of workers.
Owner:   Youssef

Inputs:  number of sessions, output root, seed, optional background WAVs
         (data/noise/*.wav, for babble; skipped if there are none).
Outputs: {out}/raw/SIMxxxx_S01_sim.wav / .csv (key log) / .json (metadata),
         {out}/aligned/SIMxxxx_S01_sim.csv (exact labels) / .json, and
         {out}/manifest.csv (docs/data_format.md).

CLI (from the repo root):
  python -m sim.generate --n 1000 --out data/synthetic --seed 42 [--workers 4]
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date as date_cls
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common.formats import (SAMPLE_RATE, SessionPaths, make_base, write_key_log, write_labels,
                            write_manifest, write_meta, write_wav)
from common.morse import text_to_elements, unit_ms
from sim import audio as sa
from sim.fist import (ClockParams, FistParams, labels_to_key_log, nominal_units, sample_clock,
                      sample_fist, simulate_keying, true_alignment)
from sim.text import random_text

IMPAIRMENTS: tuple[str, ...] = ("noise", "fading", "echo", "interferer", "clicks", "babble")


@dataclass(frozen=True)
class ChannelParams:
    """Tone and channel of one session; an impairment set to None is off."""

    tone_hz: float = 700.0
    tone_drift: float = 0.0                  # max relative pitch excursion (0.01 = 1 %)
    waveform: str = "sine"                   # "sine" or "square"
    edge_ms: float = sa.EDGE_MS
    snr_db: float | None = None              # white/pink noise at this SNR (contract definition)
    noise_kind: str = "white"
    fading: dict[str, float] | None = None   # depth_db, rate_hz
    echo: dict[str, float] | None = None     # rt60_s, drr_db
    interferer: dict[str, float] | None = None  # offset_hz, sir_db (signal-to-interferer)
    clicks: dict[str, float] | None = None   # rate_hz, level_db (click peak vs tone RMS)
    babble: dict[str, float] | None = None   # sbr_db (signal-to-babble)
    output_peak: float = 0.5                 # final peak level (full scale = 1)

    def active(self) -> list[str]:
        on = {"noise": self.snr_db is not None, "fading": self.fading, "echo": self.echo,
              "interferer": self.interferer, "clicks": self.clicks, "babble": self.babble}
        return [name for name in IMPAIRMENTS if on[name]]


def sample_channel(rng: np.random.Generator, babble_available: bool) -> ChannelParams:
    """Random tone and impairments; each impairment is optional with a random strength."""
    def maybe(p: float) -> bool:
        return bool(rng.random() < p)

    return ChannelParams(
        tone_hz=float(rng.uniform(500.0, 1000.0)),
        tone_drift=float(rng.uniform(0.0, 0.02)),
        waveform="square" if maybe(0.5) else "sine",
        snr_db=float(rng.uniform(-15.0, 20.0)) if maybe(0.85) else None,
        noise_kind="pink" if maybe(0.5) else "white",
        fading={"depth_db": float(rng.uniform(3, 20)), "rate_hz": float(rng.uniform(0.05, 0.5))}
        if maybe(0.3) else None,
        echo={"rt60_s": float(rng.uniform(0.1, 0.6)), "drr_db": float(rng.uniform(0, 15))}
        if maybe(0.3) else None,
        interferer={"offset_hz": float(rng.choice([-1, 1]) * rng.uniform(30, 200)),
                    "sir_db": float(rng.uniform(3, 20))} if maybe(0.25) else None,
        clicks={"rate_hz": float(rng.uniform(0.2, 5)), "level_db": float(rng.uniform(0, 20))}
        if maybe(0.2) else None,
        babble={"sbr_db": float(rng.uniform(0, 20))} if babble_available and maybe(0.3) else None,
        output_peak=float(rng.uniform(0.2, 0.9)),
    )


@dataclass
class SimSession:
    base: str
    audio: np.ndarray                 # float32, 8 kHz, as written to the WAV
    labels: pd.DataFrame
    key_log: pd.DataFrame
    meta: dict[str, Any]
    alignment: dict[str, Any]         # ground truth for alignment/align.py
    components: dict[str, np.ndarray] = field(default_factory=dict)  # scaled like audio (tests)


def _interfering_signal(n_samples: int, tone_hz: float, offset_hz: float,
                        rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Another keyer (own fist and text) at a nearby pitch; returns (signal, mark mask, info)."""
    fist = sample_fist(rng)
    duration_ms = n_samples / SAMPLE_RATE * 1000.0
    start_ms = float(rng.uniform(0.0, duration_ms / 2))
    text = random_text(rng, target_units=(duration_ms - start_ms) / unit_ms(fist.wpm))
    labels = simulate_keying(text, fist, rng, start_ms=start_ms)
    labels = labels[labels["t_start_ms"] < duration_ms]
    pitch = float(np.clip(tone_hz + offset_hz, 450.0, 1150.0))
    freq = sa.tone_frequency(n_samples, pitch, 0.005, rng)
    signal = sa.keying_envelope(labels, n_samples) * sa.oscillator(freq, "sine", rng)
    info = {"tone_hz": pitch, "wpm": fist.wpm, "text": text}
    return signal, sa.mark_mask(labels, n_samples), info


def render_audio(labels: pd.DataFrame, n_samples: int, channel: ChannelParams,
                 rng: np.random.Generator, noise_files: list[Path]) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Tone through the room and channel; every level is set relative to P_tone.

    P_tone = mean power of the received tone (after fading and echo) over the
    labelled mark samples. Returns (audio, components, extra info for metadata).
    """
    extra: dict[str, Any] = {}
    freq = sa.tone_frequency(n_samples, channel.tone_hz, channel.tone_drift, rng)
    tone = sa.keying_envelope(labels, n_samples, edge_ms=channel.edge_ms) * sa.oscillator(
        freq, channel.waveform, rng)
    if channel.fading:
        tone *= sa.fading_gain(n_samples, channel.fading["depth_db"], channel.fading["rate_hz"], rng)
    room = (sa.room_impulse_response(channel.echo["rt60_s"], channel.echo["drr_db"], rng)
            if channel.echo else None)
    if room is not None:
        tone = sa.apply_room(tone, room)
    p_tone = sa.mean_power(tone, sa.mark_mask(labels, n_samples))
    components = {"tone": tone}

    if channel.interferer:
        signal, mask, info = _interfering_signal(n_samples, channel.tone_hz,
                                                 channel.interferer["offset_hz"], rng)
        if room is not None:
            signal = sa.apply_room(signal, room)
        p_signal = sa.mean_power(signal, mask)
        if p_signal > 0:
            components["interferer"] = signal * np.sqrt(
                p_tone / 10 ** (channel.interferer["sir_db"] / 10) / p_signal)
        extra["interferer"] = info
    if channel.clicks:
        amplitude = np.sqrt(p_tone) * 10 ** (channel.clicks["level_db"] / 20)
        components["clicks"] = sa.clicks(n_samples, channel.clicks["rate_hz"], amplitude, rng)
    if channel.babble and noise_files:
        path = noise_files[int(rng.integers(0, len(noise_files)))]
        babble, offset_s = sa.load_background(path, n_samples, rng)
        components["babble"] = babble * np.sqrt(p_tone / 10 ** (channel.babble["sbr_db"] / 10))
        extra["babble"] = {"file": path.name, "offset_s": offset_s}
    if channel.snr_db is not None:
        noise = (sa.pink_noise if channel.noise_kind == "pink" else sa.white_noise)(n_samples, rng)
        components["noise"] = sa.unit_power(noise) * np.sqrt(p_tone / 10 ** (channel.snr_db / 10))

    mix = np.sum(list(components.values()), axis=0)
    gain = channel.output_peak / max(float(np.max(np.abs(mix))), 1e-12)
    components = {name: x * gain for name, x in components.items()}
    return (mix * gain).astype(np.float32), components, extra


def simulate_session(index: int, seed: int, noise_files: list[Path] | None = None,
                     date: str | None = None, fist: FistParams | None = None,
                     channel: ChannelParams | None = None,
                     clock: ClockParams | None = None) -> SimSession:
    """Session `index` of the dataset with this seed (fist/channel/clock can be forced, for tests)."""
    noise_files = noise_files or []
    rng = np.random.default_rng([seed, index])
    keyer_id = f"SIM{index + 1:04d}"
    base = make_base(keyer_id, "S01", "sim")
    fist = fist or sample_fist(rng)
    channel = channel or sample_channel(rng, babble_available=bool(noise_files))
    clock = clock or sample_clock(rng)

    lead_s, tail_s = float(rng.uniform(0.3, 1.5)), float(rng.uniform(1.0, 2.0))
    target_s = float(rng.uniform(8.0, 20.0))
    # This fist's stretches make "PARIS " longer or shorter than its 50 nominal units.
    units = nominal_units(fist)
    stretch = sum(units[e] for e in text_to_elements("PARIS ")) / 50.0
    target_units = (target_s - lead_s - tail_s) * 1000.0 / unit_ms(fist.wpm) / stretch
    text = random_text(rng, target_units)

    labels = simulate_keying(text, fist, rng, start_ms=lead_s * 1000.0)
    duration_s = float(labels["t_end_ms"].iloc[-1]) / 1000.0 + tail_s
    n_samples = int(np.ceil(duration_s * SAMPLE_RATE))
    audio, components, extra = render_audio(labels, n_samples, channel, rng, noise_files)
    key_log = labels_to_key_log(labels, n_samples / SAMPLE_RATE, clock, rng)

    channel_meta = asdict(channel) | {"impairments": channel.active()}
    for name, info in extra.items():  # add rendering details next to the sampled strengths
        channel_meta[name] = (channel_meta.get(name) or {}) | info
    meta = {
        "keyer_id": keyer_id, "session_id": "S01", "condition": "sim", "text_keyed": text,
        "mic": "synthetic", "distance_cm": None, "date": date or date_cls.today().isoformat(),
        "sample_rate": SAMPLE_RATE, "duration_s": round(n_samples / SAMPLE_RATE, 6),
        "fist": asdict(fist), "clock": asdict(clock), "channel": channel_meta,
        "seed": seed, "sim_index": index, "notes": "fist simulator v1",
    }
    return SimSession(base, audio, labels, key_log, meta, true_alignment(clock), components)


def write_session(session: SimSession, out: Path) -> dict[str, Any]:
    """Write the five files of one session; return its manifest row."""
    paths = SessionPaths(out, session.base)
    paths.wav.parent.mkdir(parents=True, exist_ok=True)
    paths.labels.parent.mkdir(parents=True, exist_ok=True)
    write_wav(paths.wav, session.audio)
    write_key_log(paths.key_log, session.key_log)
    write_meta(paths.meta, session.meta)
    write_labels(paths.labels, session.labels)
    write_meta(paths.aligned_meta, session.meta | {"alignment": session.alignment})
    channel = session.meta["channel"]
    return {
        "base": session.base, "keyer_id": session.meta["keyer_id"],
        "wpm": session.meta["fist"]["wpm"],
        "snr_db": channel["snr_db"] if channel["snr_db"] is not None else np.nan,
        "waveform": channel["waveform"],
        "impairments": ";".join(channel["impairments"]) or "none",
        "text_keyed": session.meta["text_keyed"],
    }


def _generate_one(job: tuple[int, int, str, tuple[str, ...], str]) -> dict[str, Any]:
    index, seed, out, noise_files, date = job
    session = simulate_session(index, seed, [Path(p) for p in noise_files], date)
    return write_session(session, Path(out))


def generate_dataset(n_sessions: int, out: Path, seed: int = 0, workers: int = 1,
                     noise_dir: Path | None = Path("data/noise"), date: str | None = None,
                     echo=print) -> pd.DataFrame:
    """Generate sessions 0..n-1 into `out` and write the manifest; refuses an existing dataset."""
    out = Path(out)
    if (out / "manifest.csv").exists():
        raise FileExistsError(f"{out / 'manifest.csv'} exists: choose another --out or delete it")
    noise_files = tuple(sorted(str(p) for p in noise_dir.glob("*.wav"))) if noise_dir and noise_dir.is_dir() else ()
    echo(f"Generating {n_sessions} sessions into {out} (seed {seed}, {workers} worker(s), "
         f"{len(noise_files)} background file(s){'' if noise_files else ': babble skipped'})")
    date = date or date_cls.today().isoformat()
    jobs = [(i, seed, str(out), noise_files, date) for i in range(n_sessions)]
    rows: list[dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, row in enumerate(pool.map(_generate_one, jobs, chunksize=8), start=1):
                rows.append(row)
                if i % 100 == 0:
                    echo(f"  {i}/{n_sessions}")
    else:
        for i, job in enumerate(jobs, start=1):
            rows.append(_generate_one(job))
            if i % 100 == 0:
                echo(f"  {i}/{n_sessions}")
    manifest = pd.DataFrame(rows, columns=["base", "keyer_id", "wpm", "snr_db", "waveform",
                                           "impairments", "text_keyed"])
    out.mkdir(parents=True, exist_ok=True)
    write_manifest(out / "manifest.csv", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sim.generate",
                                     description="Generate synthetic Morse sessions (fist simulator v1).")
    parser.add_argument("--n", type=int, required=True, help="number of sessions")
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"), help="output root")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1, help="worker processes")
    parser.add_argument("--noise-dir", type=Path, default=Path("data/noise"),
                        help="background WAVs for babble (skipped if empty)")
    args = parser.parse_args(argv)
    if args.n < 1 or args.workers < 1:
        parser.error("--n and --workers must be >= 1")
    started = time.perf_counter()
    try:
        manifest = generate_dataset(args.n, args.out, args.seed, args.workers, args.noise_dir)
    except FileExistsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    elapsed = time.perf_counter() - started
    snr = manifest["snr_db"].dropna()
    noise = f"{len(snr)} with noise, SNR {snr.min():.1f} to {snr.max():.1f} dB" if len(snr) else "no noise"
    print(f"Done: {len(manifest)} sessions in {elapsed:.1f} s -> {args.out / 'manifest.csv'} | "
          f"WPM {manifest['wpm'].min():.1f}-{manifest['wpm'].max():.1f} | {noise}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
