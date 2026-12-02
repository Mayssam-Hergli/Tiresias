"""Tests for the DSP front end (dsp/): Goertzel, tone tracking, band-pass, AGC, durations, frontend.

Performance on simulated sessions (120 sessions, every impairment on), measured when tuning
(AGC min_ratio 10): mark count within 2 % of the truth for every session without impairments
at >= 0 dB SNR, ~79 % of all sessions at >= 10 dB (the misses are echo, interferers within
~100 Hz, deep fading and clicks), ~46 % at -5..0 dB and ~3 % below -5 dB, where a 20 ms
threshold detector has no chance (M2's job). No false marks in silence.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import sosfilt, sosfreqz

from common.morse import MARKS
from dsp import agc as agcmod
from dsp import bandpass, durations, envelope, frontend, goertzel
from sim.fist import FistParams
from sim.generate import ChannelParams, simulate_session

FS = 8000


def sine(freq: float, seconds: float, amplitude: float = 1.0) -> np.ndarray:
    return amplitude * np.sin(2 * np.pi * freq * np.arange(int(seconds * FS)) / FS)


def mark_times(runs: list[tuple[bool, float]]) -> np.ndarray:
    t, out = 0.0, []
    for on, d in runs:
        if on:
            out.append((t, t + d))
        t += d
    return np.array(out).reshape(-1, 2)


def truth_marks(session) -> np.ndarray:
    return session.labels[session.labels.element.isin(MARKS)][["t_start_ms", "t_end_ms"]].to_numpy()


# ---------------------------------------------------------------- Goertzel

def test_goertzel_power_is_the_dft_at_that_frequency() -> None:
    frame = np.random.default_rng(0).normal(size=160)
    for f in (700.0, 733.3, 1200.0):
        dft = np.sum(frame * np.exp(-2j * np.pi * f * np.arange(160) / FS))
        assert goertzel.goertzel_power(frame, f) == pytest.approx(abs(dft) ** 2, rel=1e-9)


def test_goertzel_frames_measure_sine_amplitude_on_contract_frames() -> None:
    mags = goertzel.goertzel_frames(sine(700.0, 1.0, 0.3), 700.0)
    assert len(mags) == 1 + (FS - 160) // 40                    # contract frame count
    assert np.allclose(mags, 0.3, rtol=0.01)
    assert goertzel.goertzel_frames(sine(1000.0, 1.0, 0.3), 700.0).max() < 0.003  # 300 Hz away


def keyed_sine(freq: float, seconds: float = 4.0, period_s: float = 0.2) -> np.ndarray:
    t = np.arange(int(seconds * FS)) / FS
    return np.sin(2 * np.pi * freq * t) * ((t % period_s) < period_s / 2)


def test_track_tone_finds_a_keyed_tone() -> None:
    assert goertzel.track_tone(keyed_sine(733.0)) == pytest.approx(733.0, abs=3.0)
    noisy = keyed_sine(1080.0) * 0.1 + np.random.default_rng(1).normal(0, 0.1, 4 * FS)
    assert goertzel.track_tone(noisy) == pytest.approx(1080.0, abs=5.0)
    assert goertzel.track_tone(np.zeros(FS)) == goertzel.DEFAULT_TONE_HZ


def test_track_tone_on_simulated_sessions() -> None:
    for index in range(20):
        s = simulate_session(index, seed=31)
        snr = s.meta["channel"]["snr_db"]
        if snr is not None and snr < -10:
            continue
        # the simulated tone drifts by up to 2 % around tone_hz
        assert goertzel.track_tone(s.audio) == pytest.approx(s.meta["channel"]["tone_hz"], abs=25.0), index


def test_clicks_are_held_but_tone_bursts_are_not() -> None:
    magnitude = np.array([0.0, 0.0, 0.9, 0.0, 1.0, 1.0, 1.0])
    broadband = np.array([0.01, 0.01, 0.8, 0.01, 0.01, 0.9, 0.01])   # frames 2 and 5 are clicks
    cleaned, last = goertzel.suppress_clicks(magnitude, broadband, np.full(7, 0.01))
    np.testing.assert_allclose(cleaned, [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    assert last == 1.0


# ---------------------------------------------------------------- band-pass

def test_bandpass_passes_the_tone_and_rejects_300_hz_away() -> None:
    sos = bandpass.design_bandpass(700.0, 100.0)
    freqs, response = sosfreqz(sos, worN=[400.0, 700.0, 1000.0], fs=FS)
    gain_db = 20 * np.log10(np.abs(response))
    assert gain_db[1] == pytest.approx(0.0, abs=0.5)
    assert gain_db[0] < -30 and gain_db[2] < -30


def test_bandpass_stream_equals_offline_causal_filter() -> None:
    x = np.random.default_rng(0).normal(size=5000)
    sos = bandpass.design_bandpass(700.0)
    stream = bandpass.BandpassStream(sos)
    chunks = np.split(x, [123, 1000, 1001, 4000])
    np.testing.assert_allclose(np.concatenate([stream.process(c) for c in chunks]), sosfilt(sos, x), atol=1e-12)
    np.testing.assert_allclose(bandpass.apply_bandpass(x, sos), sosfilt(sos, x))


# ---------------------------------------------------------------- envelope and AGC

@pytest.mark.parametrize("method", ["goertzel", "rectify_lowpass", "hilbert"])
def test_envelope_methods_give_sine_amplitude_on_contract_frames(method: str) -> None:
    env, rate = envelope.envelope(sine(700.0, 1.0, 0.5), method=method, smoothing_ms=0.0, tone_hz=700.0)
    assert rate == 200.0 and len(env) == 1 + (FS - 160) // 40
    assert np.median(env) == pytest.approx(0.5, rel=0.03)


def test_envelope_rejects_unknown_method() -> None:
    with pytest.raises(ValueError, match="method"):
        envelope.envelope(np.zeros(FS), method="magic")


def keyed_magnitude(n: int = 2000, level: float = 1.0, noise: float = 0.01) -> np.ndarray:
    rng = np.random.default_rng(0)
    keyed = (np.arange(n) // 20) % 2 == 0  # 100 ms on, 100 ms off
    return level * keyed + noise * rng.rayleigh(size=n)


def test_agc_output_does_not_depend_on_the_input_level() -> None:
    near, far = agcmod.agc(keyed_magnitude(level=1.0, noise=0.01), 200.0), agcmod.agc(
        keyed_magnitude(level=0.01, noise=0.0001), 200.0)
    np.testing.assert_allclose(near, far, atol=1e-9)
    stream_near = agcmod.AGCStream(200.0).process(keyed_magnitude(level=1.0, noise=0.01))
    stream_far = agcmod.AGCStream(200.0).process(keyed_magnitude(level=0.01, noise=0.0001))
    np.testing.assert_allclose(stream_near, stream_far, atol=1e-9)


def test_agc_keeps_pure_noise_below_the_threshold() -> None:
    noise = np.random.default_rng(2).rayleigh(size=6000)  # 30 s of noise-only frames
    for normalized in (agcmod.agc(noise, 200.0), agcmod.AGCStream(200.0).process(noise)):
        assert np.mean(normalized > 0.55) < 0.01


# ---------------------------------------------------------------- durations

def test_hysteresis_and_glitch_removal() -> None:
    env = np.array([0.0, 0.5, 0.6, 0.5, 0.46, 0.44, 0.5, 0.56])
    np.testing.assert_array_equal(durations.to_key_states(env),
                                  [False, False, True, True, True, False, False, True])
    runs = [(False, 100.0), (True, 4.0), (False, 50.0), (True, 60.0), (False, 3.0), (True, 70.0)]
    assert durations.remove_glitches(runs, 10.0) == [(False, 154.0), (True, 133.0)]


def test_edges_are_interpolated_to_the_half_height_crossing() -> None:
    env = np.array([0.0, 0.0, 0.25, 0.75, 1.0, 1.0, 1.0, 0.8, 0.2, 0.0, 0.0])
    runs = durations.durations_from_envelope(env, 200.0, total_ms=65.0, min_ms=0.0)
    # rising 0.5 crossing halfway between frames 2 and 3 (centres 20, 25 ms);
    # falling halfway between frames 7 and 8 (centres 45, 50 ms)
    assert [on for on, _ in runs] == [False, True, False]
    assert runs[0][1] == pytest.approx(22.5) and runs[1][1] == pytest.approx(47.5 - 22.5)
    assert sum(d for _, d in runs) == pytest.approx(65.0)


# ---------------------------------------------------------------- front end on simulated sessions

@pytest.mark.parametrize("wpm", [5.0, 20.0, 40.0])
def test_frontend_recovers_the_marks_of_a_noisy_session(wpm: float) -> None:
    fist = FistParams(wpm=wpm, jitter=0.2, speed_drift=0.005)
    s = simulate_session(0, seed=41, fist=fist, channel=ChannelParams(tone_hz=820.0, snr_db=5.0))
    out = frontend.run_frontend(s.audio)
    assert out.tone_hz == pytest.approx(820.0, abs=5.0)
    got, truth = mark_times(out.durations), truth_marks(s)
    assert len(got) == len(truth)
    assert np.median(np.abs(got - truth)) < 2.0
    assert all(a[0] != b[0] for a, b in zip(out.durations, out.durations[1:]))   # alternate
    assert sum(d for _, d in out.durations) == pytest.approx(len(s.audio) / FS * 1000)
    assert out.spectrogram.shape == (129, 1 + (len(s.audio) - 160) // 40)


def test_no_false_marks_in_a_minute_of_noise() -> None:
    from sim.audio import pink_noise, white_noise
    for k, make in enumerate((white_noise, pink_noise)):
        out = frontend.run_frontend(0.05 * make(60 * FS, np.random.default_rng(k)), with_spectrogram=False)
        assert len(mark_times(out.durations)) == 0


def test_frontend_is_exact_without_impairments_from_0_db() -> None:
    rng = np.random.default_rng(5)
    for index in range(12):
        channel = ChannelParams(tone_hz=float(rng.uniform(500, 1000)), waveform=str(rng.choice(["sine", "square"])),
                                snr_db=float(rng.uniform(0, 20)), noise_kind=str(rng.choice(["white", "pink"])))
        s = simulate_session(index, seed=42, channel=channel)
        got = mark_times(frontend.run_frontend(s.audio, with_spectrogram=False).durations)
        assert len(got) == len(truth_marks(s)), (index, channel.snr_db)


def test_clicks_do_not_create_marks() -> None:
    channel = ChannelParams(snr_db=15.0, clicks={"rate_hz": 4.0, "level_db": 15.0})
    s = simulate_session(2, seed=43, fist=FistParams(wpm=15, jitter=0.1), channel=channel)
    got = mark_times(frontend.run_frontend(s.audio, with_spectrogram=False).durations)
    assert len(got) == len(truth_marks(s))


def test_stft_follows_the_contract() -> None:
    audio = np.random.default_rng(0).normal(0, 0.1, FS)
    spec = frontend.stft(audio)
    assert spec.shape == (129, 1 + (FS - 160) // 40)
    frame = audio[400:560] * np.hanning(160)
    np.testing.assert_allclose(spec[:, 10], 20 * np.log10(np.abs(np.fft.rfft(frame, 256)) + 1e-6))


# ---------------------------------------------------------------- streaming

def stream(audio: np.ndarray, config: frontend.FrontendConfig | None = None, seed: int = 0):
    """Feed audio in random chunks (1-400 samples); collect everything that comes out."""
    rng = np.random.default_rng(seed)
    fe = frontend.StreamingFrontend(config)
    runs, columns, i = [], [], 0
    while i < len(audio):
        n = int(rng.integers(1, 400))
        out = fe.process(audio[i:i + n])
        runs += out.durations
        columns.append(out.spectrogram)
        i += n
    return fe, runs, np.concatenate(columns, axis=1)


def test_streaming_frontend_matches_the_labels_and_flushes_the_last_silence() -> None:
    s = simulate_session(0, seed=44, fist=FistParams(wpm=18, jitter=0.15),
                        channel=ChannelParams(tone_hz=700.0, snr_db=10.0))
    fe, runs, columns = stream(s.audio, frontend.FrontendConfig(tone_hz=700.0))
    truth = truth_marks(s)
    got = mark_times(runs)
    assert all(a[0] != b[0] for a, b in zip(runs, runs[1:]))          # still alternating
    assert len(got) == len(truth)
    # durations (not absolute times: a flushed silence is cut short) match the labels; the very
    # first marks come out a few ms long while the causal AGC still has too few marks in its window
    np.testing.assert_allclose(np.diff(got, axis=1), np.diff(truth, axis=1), atol=10.0)
    np.testing.assert_allclose(np.diff(got, axis=1)[3:], np.diff(truth, axis=1)[3:], atol=4.0)
    assert runs[-1][0] is False                                        # the final silence came out
    np.testing.assert_allclose(columns, frontend.stft(s.audio), atol=1e-9)


def test_streaming_frontend_finds_the_tone_by_itself() -> None:
    s = simulate_session(1, seed=45, fist=FistParams(wpm=20), channel=ChannelParams(tone_hz=940.0, snr_db=10.0))
    fe, runs, _ = stream(s.audio)
    assert fe.tone_hz == pytest.approx(940.0, abs=10.0)
    assert len(mark_times(runs)) == len(truth_marks(s))
