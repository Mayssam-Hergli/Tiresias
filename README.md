# TIRESIAS

**A live Morse code decoder that also identifies who is keying: "the human fist".**
Signal processing + ML course project, INSAT (Tunis).

Named after the blind prophet who understood birds by ear alone: the decoder never sees the key, it
only hears it. An ESP32 with a push button and a passive buzzer plays a ~700 Hz tone while the button
is held, and logs every press and release (plus clock heartbeats) over serial, so every recording
labels itself. The laptop listens through its microphone at 8 kHz, runs a DSP front end (Goertzel tone
tracking, gain control, envelope, durations), decodes the Morse with interchangeable decoders (B0
fixed threshold, B1 adaptive k-means, M1 BiGRU + CTC on durations, M2 streaming CNN + GRU + CTC on
spectrograms, M3 = M2 + a character language model), identifies the operator from their timing style,
and shows everything on a live dashboard. Models are trained on synthetic keying from a fist simulator
only, then tested on real recordings of people they never saw.

## Status

**Built and tested in software** (`main`, 261 tests; 267 with PR #20):

- [x] Data contract and shared helpers (`docs/data_format.md`, `common/`)
- [x] ESP32 firmware: interrupt-driven key logging (µs timestamps, debounce, heartbeats) + buzzer tone; compiles, **not yet run on the board**
- [x] Recorder (mic + serial on one clock), with fake ESP32 / fake mic modes for testing without hardware
- [x] Fist simulator (5–40 WPM, jitter, gap stretches, drift; noise, fading, echo, interferer, clicks, babble) and 4000 simulated sessions
- [x] Label alignment (clock offset + drift, audio lag + sound-card drift, element classes) and dataset loader
- [x] DSP front end, offline and streaming
- [x] Decoders B0, B1, M1, M2 and bonus M3, all behind one `decode()` interface
- [x] Live pipeline (terminal) and live dashboard (matplotlib)
- [x] Operator identification (fist features, XGBoost, distance-based "unknown" flag, EER, t-SNE)
- [x] Evaluation splits and metrics; experiments E1–E3 run on simulated data (PR #20, ready to merge), E4 / E6 ready for real data
- [x] Recording protocol and consent form

**Still to do:**

- [ ] Merge PR #20 (experiments E1–E6 code, E1–E3 results and figures)
- [ ] Hardware: wire the button and buzzer, flash, run the 30 s end-to-end test ([firmware/keyer/README.md](firmware/keyer/README.md))
- [ ] Record 10 keyers × ~10 min ([protocol/recording_protocol.md](protocol/recording_protocol.md)), `python -m alignment.align --all` → **G1, tag `v0.1-g1`**
- [ ] Live demo with B1 on the real keyer → **G2, tag `v0.2-g2`**
- [ ] Train operator ID on the real keyers; run E4 (sim → real) and E6 (identification) on real data
- [ ] Build freeze → **G3, tag `v0.3-g3`**; day 7 integration on the hardware
- [ ] Report + two full demo rehearsals → **`v1.0`**
- [ ] Optional bonuses not started: live adaptation (`adaptation/`, E5), B2 HSMM decoder (`decoders/b2_hsmm/`)

Trained models live in `checkpoints/` (gitignored): retrain them with the commands below, or copy
the files across machines.

## Results so far (simulated keyers)

Character error rate, 15 sessions per point (`report/results/`, figures in `report/figures/`):

| | B0 fixed | B1 adaptive | M1 durations | M2 spectrogram |
|---|---|---|---|---|
| Noise, SNR ≥ 0 dB | 0 % | 0 % | 0 % | 1–2 % |
| Noise, −5 dB | 76 % | 100 % | 98 % | **4.6 %** |
| Noise, −10 dB | 87 % | 87 % | 97 % | **37 %** |
| Speed 5–40 WPM (10 dB) | fails outside 15–25 WPM | up to 18.5 % (5 WPM) | **0 %** | ≤ 2.5 % |
| Echo / fading | 11 % / 19 % | 15 % / 23 % | 11 % / 20 % | **3 % / 2 %** |
| 2nd Morse signal 60–150 Hz away, SIR 6 / 3 dB | ≤ 1 % | ≤ 1 % | ≤ 3 % | 24 % / 34 % |

The classical chain is exact on clean signals; M2 keeps reading the Morse in noise, echo and fading
where the threshold front end gives up, but a second Morse signal close in pitch confuses it while the
narrow-band front end ignores it. M3's language model cuts M2's error at −10 dB from 46 % to 38.5 %.
Operator ID on simulated keyers: ~97 % accuracy, 1.8 % unknown-keyer EER. Real-data numbers come with
the recordings.

## Folder map

| Folder | What it holds |
|---|---|
| `firmware/keyer/` | ESP32 sketch: tone (`keyer.ino`), key logging + serial protocol (`key_log.h`), wiring guide |
| `recorder/` | Laptop recorder: mic audio + serial key log + metadata for one session |
| `sim/` | Fist simulator: synthetic keying and audio, dataset generator |
| `dsp/` | Front end: Goertzel tone tracking, click hold, AGC, envelope, durations, STFT (offline + streaming) |
| `decoders/` | `decode()` interface (`base.py`), B0, B1, M1, M2, M3 (bonus); B2 stub |
| `alignment/` | Key log → labels on the audio timeline; dataset loader for M1/M2 |
| `operator_id/` | Fist features, XGBoost, unknown flag, EER, t-SNE, `identify()` |
| `live/` | Real-time pipeline (`stream.py`) and dashboard (`dashboard.py`) |
| `eval/` | Metrics, splits, experiments E1–E6 |
| `adaptation/` | Bonus, not started |
| `protocol/` | Recording protocol and consent form |
| `report/` | Figures and result tables for the report |
| `data/` | `raw/`, `aligned/`, `synthetic/`, `noise/`. **Gitignored** |
| `docs/` | Data contract, work split and gates |

## Setup

Python 3.11 (developed with [uv](https://docs.astral.sh/uv/)):

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv -r requirements.txt
uv pip install --python .venv torch --torch-backend=auto   # CUDA build if an NVIDIA GPU is present
.venv/Scripts/python -m pytest                              # Linux / macOS: .venv/bin/python
```

Firmware: wiring, flashing and a first end-to-end test are in [firmware/keyer/README.md](firmware/keyer/README.md).

## How to run

All commands run from the repo root with the venv's Python. Data, recordings and trained models
stay out of git (`data/`, `checkpoints/`).

| Step | Command |
|---|---|
| Synthetic data | `python -m sim.generate --n 4000 --out data/synthetic --seed 42 --workers 8` |
| Example figures | `python scripts/plot_examples.py --root data/synthetic --n 3` |
| Record one keyer (ESP32 on COM5) | `python -m recorder.record --keyer K03 --session S01 --condition quiet --text "..." --distance-cm 50 --port COM5 --seconds 300` |
| Record without hardware | `python -m recorder.record --keyer K99 --session S01 --condition quiet --fake-serial "CQ DE K99" --seconds 10 --fake-audio` |
| Label the recordings | `python -m alignment.align --all --root data` |
| Train M1 (durations, ~22 min on a laptop GPU) | `python -m decoders.m1_bigru_ctc.train --steps 6000 --out checkpoints/m1.pt` |
| Train M2 (spectrogram) | `python -m decoders.m2_cnn_gru_ctc.train --steps 8000 --out checkpoints/m2.pt`, then continue with `--init checkpoints/m2.pt --steps 12000 --lr 5e-4` |
| M3 language model | `python -m decoders.m3_lm.lm --out checkpoints/m3_lm.pkl` (also built automatically on first use) |
| Train operator ID | `python -m operator_id.train --root data` (or `--simulate 10` before the recordings exist) |
| Live decoding in the terminal | `python -m live.stream --decoder b1` (`b0`, `b1`, `m1`, `m2`, `m3`; `--wav file.wav` instead of the mic; `--operator-model checkpoints/operator_id.pkl`) |
| Live dashboard | `python -m live.dashboard --decoder m1 --operator-model checkpoints/operator_id.pkl` |
| Experiments | `python -m eval.e1_noise`, `eval.e2_speed`, `eval.e3_interference`, `eval.e4_sim_to_real`, `eval.e6_identification` (after PR #20; results in `report/results/`, figures in `report/figures/`) |

## Docs

- [docs/data_format.md](docs/data_format.md): data contract (audio, key log, metadata, labels, naming, `decode()` interface)
- [docs/work_split.md](docs/work_split.md): 8-day plan and gates G1–G3
- [protocol/recording_protocol.md](protocol/recording_protocol.md) and [protocol/consent_form.md](protocol/consent_form.md)
- [CLAUDE.md](CLAUDE.md): project memory and git workflow

## Data and privacy

Recordings of classmates are **never** committed. Keyers are identified only by anonymous codes
(K01, K02, ...); the code-to-name mapping is kept offline, outside the repo. Signed consent forms are
never stored in the repo either. The repository is public.
