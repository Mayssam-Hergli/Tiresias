# TIRESIAS

**A live Morse code decoder that also identifies who is keying: "the human fist".**
Signal processing + ML course project, INSAT.

An ESP32 with a push button and a passive buzzer plays a ~700 Hz tone while the button is held, and logs
press/release times (plus periodic clock heartbeats) over serial. The laptop listens through its
microphone at 8 kHz and runs a DSP front end (Goertzel tone tracking, bandpass, gain control, envelope,
durations). It decodes the Morse with several interchangeable decoders (fixed threshold, adaptive
k-means/GMM, Transformer-or-BiGRU + CTC on durations, streaming CNN + GRU + CTC on spectrograms),
identifies the operator from their timing style, and shows everything on a live dashboard. Models are
pre-trained on synthetic keying from a fist simulator and tested on real recordings of classmates who
were never seen in training.

## Folder map

| Folder | What it holds | Owner |
|---|---|---|
| `firmware/keyer/` | ESP32 Arduino sketch: debounced button, ~700 Hz PWM tone, serial press/release/heartbeat log | Mayssam (tone) + Youssef (key logging) |
| `recorder/` | Laptop recorder: mic audio + serial key log + metadata for one session | Youssef |
| `sim/` | Fist simulator: synthetic keying (jitter, drift, ratios, gaps) and audio (tone, noise, reverb) | Youssef |
| `dsp/` | Front end: Goertzel, bandpass, AGC, envelope, durations, STFT; `frontend.py` chains them | Mayssam |
| `decoders/` | Shared `decode()` interface (`base.py`). B0 threshold, B1 adaptive k-means/GMM (Mayssam); M1 Transformer/BiGRU + CTC, M2 streaming CNN + GRU + CTC (Youssef). STRETCH: B2 HSMM, M3 LM beam search | Mayssam / Youssef |
| `alignment/` | Clock offset + drift fit from heartbeats, audio cross-correlation, dataset loader | Youssef |
| `operator_id/` | Fist features, XGBoost classifier, unknown-operator flag, EER, t-SNE plot | Mayssam |
| `live/` | Real-time streaming pipeline + pyqtgraph dashboard | Mayssam |
| `eval/` | Metrics (CER, WER, latency, ID accuracy, EER), splits, experiments E1–E6 | Youssef |
| `adaptation/` | **BONUS only**: calibration-phrase rescaling, quick M1 fine-tune, FiLM fist embedding | TBD |
| `protocol/` | Recording protocol and consent form (outlines) | Mayssam |
| `report/figures/` | Figures for the report | Both |
| `data/` | `raw/`, `aligned/`, `synthetic/`. **Gitignored**, only the `.gitkeep` files are tracked | Both |
| `docs/` | Work split, gates and data contract | Both |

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
| Record one keyer (ESP32 on COM5) | `python -m recorder.record --keyer K03 --session S01 --condition quiet --text "..." --distance-cm 50 --port COM5 --seconds 600` |
| Record without hardware | `python -m recorder.record --keyer K99 --session S01 --condition quiet --fake-serial "CQ DE K99" --seconds 10 --fake-audio` |
| Label the recordings | `python -m alignment.align --all --root data` |
| Train M1 (durations) | `python -m decoders.m1_bigru_ctc.train --steps 6000 --out checkpoints/m1.pt` |
| Train M2 (spectrogram) | `python -m decoders.m2_cnn_gru_ctc.train --steps 8000 --out checkpoints/m2.pt` |
| Train operator ID | `python -m operator_id.train --root data` (or `--simulate 10` before the recordings exist) |
| Live decoding in the terminal | `python -m live.stream --decoder b1` (`b0`, `b1`, `m1`, `m2`; `--wav file.wav` instead of the mic; `--operator-model checkpoints/operator_id.pkl`) |
| Live dashboard | `python -m live.dashboard --decoder m1 --operator-model checkpoints/operator_id.pkl` |
| Experiments | `python -m eval.e1_noise`, `eval.e2_speed`, `eval.e3_interference`, `eval.e4_sim_to_real`, `eval.e6_identification` (results in `report/results/`, figures in `report/figures/`) |

## Docs

- [docs/work_split.md](docs/work_split.md): 8-day plan, gates G1–G3, who does what
- [docs/data_format.md](docs/data_format.md): data contract (audio, key log, metadata, labels, naming, `decode()` interface)
- [protocol/recording_protocol.md](protocol/recording_protocol.md) and [protocol/consent_form.md](protocol/consent_form.md)

## Data and privacy

Recordings of classmates are **never** committed. Keyers are identified only by anonymous codes
(K01, K02, ...); the code-to-name mapping is kept offline, outside the repo. Signed consent forms are
never stored in the repo either.
