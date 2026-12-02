"""Tests for the fist simulator: keying timing, clean-tone energy, exact SNR, determinism, files."""
from __future__ import annotations

import filecmp
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from common import formats
from common.morse import MARKS, text_to_elements, total_units
from sim import audio as sa
from sim.fist import FistParams, labels_to_key_log, sample_fist, simulate_keying, speed_factors
from sim.generate import ChannelParams, generate_dataset, main, simulate_session
from sim.text import DEMO_WORDS, random_text

FS = 8000
CLEAN = ChannelParams(tone_hz=700.0, waveform="square", output_peak=0.5)  # every impairment off


# ---------------------------------------------------------------- test-only helpers (not dsp/)

def band_signal(x: np.ndarray, f0: float, half_width_hz: float = 150.0) -> np.ndarray:
    """Zero-phase band-pass around the tone (wide enough to settle within ~3 ms)."""
    sos = butter(2, [f0 - half_width_hz, f0 + half_width_hz], btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, x.astype(np.float64))


def segment_powers(x: np.ndarray, labels: pd.DataFrame, guard_ms: float = 3.0) -> pd.DataFrame:
    """Mean power of x inside each labelled element, `guard_ms` away from its edges."""
    rows = []
    for element, start, end in labels.itertuples(index=False):
        a = int((start + guard_ms) * FS / 1000)
        b = int((end - guard_ms) * FS / 1000)
        if b > a:
            rows.append((element in MARKS, float(np.mean(x[a:b] ** 2))))
    return pd.DataFrame(rows, columns=["is_mark", "power"])


def gap_mask(labels: pd.DataFrame, n: int, guard_ms: float = 5.0) -> np.ndarray:
    """Samples at least guard_ms away from every mark: only noise there when there is no echo."""
    near = np.zeros(n, dtype=bool)
    for _, start, end in labels[labels.element.isin(MARKS)].itertuples(index=False):
        near[max(int((start - guard_ms) * FS / 1000), 0):int((end + guard_ms) * FS / 1000)] = True
    return ~near


# ---------------------------------------------------------------- fist and keying

def test_zero_jitter_keying_has_exact_stretched_durations() -> None:
    fist = FistParams(wpm=20, dash_dot_ratio=3.5, gap_stretch_symbol=1.2,
                      gap_stretch_letter=1.5, gap_stretch_word=2.0)
    labels = simulate_keying("PARIS PARIS", fist, np.random.default_rng(0), start_ms=100.0)
    expected = {"dot": 60.0, "dash": 210.0, "gap_symbol": 72.0, "gap_letter": 270.0, "gap_word": 840.0}
    durations = labels.t_end_ms - labels.t_start_ms
    for element, duration in zip(labels.element, durations):
        assert duration == pytest.approx(expected[element])
    assert labels.t_start_ms.iloc[0] == 100.0
    formats.validate_labels(labels)
    assert formats.labels_text(labels) == "PARIS PARIS"


def test_default_fist_gives_paris_timing() -> None:
    labels = simulate_keying("PARIS", FistParams(wpm=20), np.random.default_rng(0), start_ms=0.0)
    assert labels.t_end_ms.iloc[-1] == pytest.approx(43 * 60.0)  # "PARIS" without the word gap


def test_sampled_fists_stay_in_range() -> None:
    rng = np.random.default_rng(1)
    for _ in range(500):
        f = sample_fist(rng)
        assert 5 <= f.wpm <= 40 and 2.5 <= f.dash_dot_ratio <= 4.0 and 0 <= f.jitter <= 0.25
        assert 7 * f.gap_stretch_word >= 1.5 * 3 * f.gap_stretch_letter - 1e-9  # word gap >> letter gap
        assert 3 * f.gap_stretch_letter >= 1.5 * f.gap_stretch_symbol - 1e-9   # letter gap >> symbol gap


def test_speed_drift_is_a_bounded_random_walk() -> None:
    factors = speed_factors(5000, FistParams(speed_drift=0.05, max_speed_change=0.25),
                            np.random.default_rng(2))
    assert factors[0] == 1.0
    assert factors.min() >= 1 / 1.25 - 1e-9 and factors.max() <= 1.25 + 1e-9
    assert np.std(np.diff(np.log(factors))) > 0  # it moves


def test_jittered_durations_never_collapse() -> None:
    fist = FistParams(wpm=40, jitter=0.25, speed_drift=0.01)
    labels = simulate_keying(" ".join(DEMO_WORDS * 5), fist, np.random.default_rng(3))
    assert ((labels.t_end_ms - labels.t_start_ms) >= 0.3 * 30.0 / 1.25 - 1e-9).all()
    formats.validate_labels(labels)


def test_random_text_uses_the_vocabulary_and_reaches_its_length() -> None:
    rng = np.random.default_rng(4)
    texts = [random_text(rng, target_units=300) for _ in range(200)]
    for text in texts:
        assert total_units(text_to_elements(text)) >= 300
    joined = " ".join(texts)
    assert all(word in joined for word in DEMO_WORDS)
    assert "CQ" in joined.split() or "DE" in joined.split()


# ---------------------------------------------------------------- audio building blocks

def test_square_wave_is_band_limited() -> None:
    x = sa.oscillator(np.full(FS, 900.0), "square", np.random.default_rng(0))
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2  # 1 Hz bins
    peak = spectrum[900]
    assert spectrum[2700] > 0.05 * peak                  # 3rd harmonic present
    assert spectrum[3500] < 1e-6 * peak                  # 5th (4500 Hz) would alias here
    assert spectrum[1700] < 1e-6 * peak                  # 7th (6300 Hz) would alias here


def test_pink_noise_has_equal_power_per_octave() -> None:
    x = sa.pink_noise(10 * FS, np.random.default_rng(0))
    assert np.mean(x ** 2) == pytest.approx(1.0)
    power = np.abs(np.fft.rfft(x)) ** 2
    hz = np.fft.rfftfreq(len(x), 1 / FS)
    low = power[(hz >= 100) & (hz < 200)].sum()
    high = power[(hz >= 1000) & (hz < 2000)].sum()
    assert low / high == pytest.approx(1.0, rel=0.3)


def test_envelope_edges_are_centred_on_label_times() -> None:
    labels = pd.DataFrame({"element": ["dash"], "t_start_ms": [100.0], "t_end_ms": [300.0]})
    env = sa.keying_envelope(labels, FS)
    assert env[800] == pytest.approx(0.5, abs=0.05) and env[2400] == pytest.approx(0.5, abs=0.05)
    assert env[800 + 24] == pytest.approx(1.0) and env[800 - 24] == pytest.approx(0.0)  # 3 ms away


# ---------------------------------------------------------------- sessions

@pytest.mark.parametrize("wpm", [5.0, 20.0, 40.0])
def test_noise_free_marks_have_more_tone_energy_than_every_space(wpm: float) -> None:
    fist = FistParams(wpm=wpm, jitter=0.25, speed_drift=0.01, gap_stretch_symbol=0.8)
    session = simulate_session(0, seed=10, fist=fist, channel=CLEAN)
    powers = segment_powers(band_signal(session.audio, 700.0), session.labels)
    weakest_mark = powers[powers.is_mark].power.min()
    loudest_space = powers[~powers.is_mark].power.max()
    assert weakest_mark > 100 * loudest_space


@pytest.mark.parametrize("snr_db", [-15.0, -5.0, 0.0, 20.0])
@pytest.mark.parametrize("noise_kind", ["white", "pink"])
def test_snr_follows_the_contract_definition(snr_db: float, noise_kind: str) -> None:
    channel = ChannelParams(snr_db=snr_db, noise_kind=noise_kind,
                            fading={"depth_db": 10.0, "rate_hz": 0.2},
                            echo={"rt60_s": 0.3, "drr_db": 5.0})
    session = simulate_session(1, seed=11, channel=channel)
    n = len(session.audio)
    p_tone = sa.mean_power(session.components["tone"], sa.mark_mask(session.labels, n))
    p_noise = sa.mean_power(session.components["noise"])
    assert 10 * np.log10(p_tone / p_noise) == pytest.approx(snr_db, abs=0.01)


@pytest.mark.parametrize("snr_db", [0.0, 10.0, 20.0])
def test_snr_measured_from_the_wav_is_within_1_db(tmp_path: Path, snr_db: float) -> None:
    """Estimated from the written file alone: noise power from the gaps, tone = marks - noise.

    Unbiased at every SNR, but below 0 dB the blind estimate from a ~15 s file
    spreads by ~0.5 dB (std) just from finite samples, so the full -15..+20 dB
    range is checked exactly on the components above instead.
    """
    channel = ChannelParams(snr_db=snr_db, noise_kind="white", output_peak=0.8)
    session = simulate_session(2, seed=12, channel=channel)
    formats.write_wav(tmp_path / "x.wav", session.audio)
    x, _ = formats.read_wav(tmp_path / "x.wav")
    x = x.astype(np.float64)
    p_noise = sa.mean_power(x, gap_mask(session.labels, len(x)))
    p_marks = sa.mean_power(x, sa.mark_mask(session.labels, len(x)))
    measured = 10 * np.log10((p_marks - p_noise) / p_noise)
    assert measured == pytest.approx(snr_db, abs=1.0)


def test_same_seed_gives_identical_sessions() -> None:
    a, b = simulate_session(7, seed=42), simulate_session(7, seed=42)
    np.testing.assert_array_equal(a.audio, b.audio)
    pd.testing.assert_frame_equal(a.labels, b.labels)
    pd.testing.assert_frame_equal(a.key_log, b.key_log)
    assert a.meta == b.meta
    assert not np.array_equal(a.audio[:1000], simulate_session(7, seed=43).audio[:1000])


def test_labels_key_log_and_metadata_are_valid_and_inside_the_audio() -> None:
    for index in range(40):
        s = simulate_session(index, seed=13)
        duration_ms = len(s.audio) / FS * 1000
        labels = formats.validate_labels(s.labels)
        assert labels.t_start_ms.iloc[0] >= 300.0                          # lead-in silence
        assert labels.t_end_ms.iloc[-1] <= duration_ms - 1000.0 + 1e-6     # >= 1 s tail (contract)
        assert formats.labels_text(labels) == s.meta["text_keyed"]
        key_log = formats.validate_key_log(s.key_log)
        assert (key_log.event == "press").sum() == labels.element.isin(MARKS).sum()
        formats.validate_meta(s.meta)
        assert np.max(np.abs(s.audio)) <= 0.9 + 1e-6                      # never clips


def test_key_log_maps_back_onto_the_labels_with_the_true_alignment() -> None:
    s = simulate_session(3, seed=14)
    a = s.alignment
    presses = s.key_log[s.key_log.event == "press"].t_esp_ms.to_numpy()
    on_audio = a["offset_ms"] + (1 + a["drift_ppm"] * 1e-6) * presses + a["lag_ms"]
    starts = s.labels[s.labels.element.isin(MARKS)].t_start_ms.to_numpy()
    np.testing.assert_allclose(on_audio, starts, atol=0.01)  # µs rounding of t_esp only
    arrivals = s.key_log[s.key_log.event == "press"].t_laptop_ms.to_numpy() + a["lag_ms"]
    assert ((arrivals - starts >= 1.0 - 1e-6) & (arrivals - starts <= 5.0 + 1e-6)).all()  # latency


def test_babble_comes_from_noise_files_or_is_skipped(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    sf.write(str(tmp_path / "room.wav"), rng.normal(0, 0.1, size=(16000 * 3, 2)), 16000)
    channel = ChannelParams(babble={"sbr_db": 6.0})
    with_file = simulate_session(4, seed=15, channel=channel, noise_files=[tmp_path / "room.wav"])
    n = len(with_file.audio)
    p_tone = sa.mean_power(with_file.components["tone"], sa.mark_mask(with_file.labels, n))
    p_babble = sa.mean_power(with_file.components["babble"])
    assert 10 * np.log10(p_tone / p_babble) == pytest.approx(6.0, abs=0.01)
    assert with_file.meta["channel"]["babble"]["file"] == "room.wav"
    assert with_file.meta["channel"]["babble"]["sbr_db"] == 6.0
    without = simulate_session(4, seed=15, channel=channel, noise_files=[])
    assert "babble" not in without.components


def test_interferer_keeps_its_sampled_strength_in_the_metadata() -> None:
    channel = ChannelParams(interferer={"offset_hz": 120.0, "sir_db": 10.0})
    s = simulate_session(5, seed=16, channel=channel)
    info = s.meta["channel"]["interferer"]
    assert info["offset_hz"] == 120.0 and info["sir_db"] == 10.0 and info["tone_hz"] == 820.0
    assert "interferer" in s.components


# ---------------------------------------------------------------- dataset and CLI

def test_dataset_files_are_valid_and_independent_of_workers(tmp_path: Path) -> None:
    one = generate_dataset(6, tmp_path / "one", seed=5, workers=1, noise_dir=None,
                           date="2026-11-29", echo=lambda _: None)
    two = generate_dataset(6, tmp_path / "two", seed=5, workers=2, noise_dir=None,
                           date="2026-11-29", echo=lambda _: None)
    pd.testing.assert_frame_equal(one, two)
    for base in one.base:
        for sub, ext in (("raw", "wav"), ("raw", "csv"), ("raw", "json"),
                         ("aligned", "csv"), ("aligned", "json")):
            name = f"{sub}/{base}.{ext}"
            assert filecmp.cmp(tmp_path / "one" / name, tmp_path / "two" / name, shallow=False), name
        paths = formats.SessionPaths(tmp_path / "one", base)
        formats.read_wav(paths.wav)
        formats.read_key_log(paths.key_log)
        formats.read_meta(paths.meta)
        formats.read_labels(paths.labels)
        assert formats.read_meta(paths.aligned_meta)["alignment"]["method"] == "exact"
    formats.read_manifest(tmp_path / "one" / "manifest.csv")


def test_cli_generates_and_refuses_to_overwrite(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["--n", "3", "--out", str(tmp_path / "sim"), "--seed", "1", "--noise-dir", str(tmp_path)]
    assert main(argv) == 0
    assert "Done: 3 sessions" in capsys.readouterr().out
    assert len(formats.read_manifest(tmp_path / "sim" / "manifest.csv")) == 3
    assert main(argv) == 2
