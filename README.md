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

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

Firmware: open `firmware/keyer/keyer.ino` in the Arduino IDE (or `arduino-cli`) with the ESP32 board package installed.

## Docs

- [docs/work_split.md](docs/work_split.md): 8-day plan, gates G1–G3, who does what
- [docs/data_format.md](docs/data_format.md): data contract (audio, key log, metadata, labels, naming, `decode()` interface)
- [protocol/recording_protocol.md](protocol/recording_protocol.md) and [protocol/consent_form.md](protocol/consent_form.md)

## Data and privacy

Recordings of classmates are **never** committed. Keyers are identified only by anonymous codes
(K01, K02, ...); the code-to-name mapping is kept offline, outside the repo. Signed consent forms are
never stored in the repo either.
