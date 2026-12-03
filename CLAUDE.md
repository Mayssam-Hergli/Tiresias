# TIRESIAS: project memory

Read this first in every session.
Interfaces: **[docs/data_format.md](docs/data_format.md)** (the data contract, the single source of truth).
Day plan and gates: [docs/work_split.md](docs/work_split.md).

## Project

TIRESIAS is a live Morse decoder that listens through a laptop microphone. 8-day student project for
the "Traitement du Signal" course at INSAT (Tunis), by Youssef and Mayssam. Named after the blind
prophet who understood birds by ear alone: the decoder never sees the key, only hears it.

- An ESP32 keyer (push button + passive buzzer, ~700 Hz PWM tone) plays hand-keyed Morse into the room.
- The ESP32 also logs every press/release (plus heartbeats) over serial, so every recording labels
  itself. These labels are used ONLY for training and scoring; decoders only ever see the audio.
- On a classical DSP front end we train decoders that cope with each sender's rhythm (their "fist"),
  and identify which operator is keying: an automated WWII "TINA".
- Python only (MATLAB only if the professor requires it; pending confirmation).

## Scope tiers

- **Must-have:** live decoder working robustly through noise (baselines B0/B1, ML decoders M1/M2),
  noise experiments E1–E3, dataset of 10 keyers × ~10 min.
- **Headline extra:** operator identification.
- **Nice-to-have, only if ahead, never after day 6:** language model in the decoder (M3), live
  adaptation to a new fist (`adaptation/`), extra decoders (B2 HSMM).
- Building stops at the end of day 6. Day 7: integration and bug fixing. Day 8: report + two full
  demo rehearsals.

## Team split and module ownership

**Since 2026-12-02 Youssef builds Mayssam's part as well** (she is busy). The table and task lists
below keep the original split, to know which planned branch each part goes on; the work is split
over many Claude sessions, so each session finishes, tests and pushes its branches.

| Path | Owner (original split) |
|---|---|
| `firmware/keyer/keyer.ino` | shared: Mayssam owns the pin/tone constants and `setupTone()`, `toneOn()`, `toneOff()`; Youssef owns key logging and the serial protocol |
| `recorder/` | Youssef |
| `sim/` | Youssef |
| `alignment/` (`align.py`, `dataset.py`) | Youssef |
| `decoders/m1_bigru_ctc/`, `decoders/m2_cnn_gru_ctc/` | Youssef |
| `eval/` (metrics, splits, E1–E6) | Youssef |
| `common/` (`morse.py`, `formats.py`) | shared, maintained by Youssef |
| `decoders/base.py` | shared |
| `dsp/` | Mayssam |
| `decoders/b0_threshold.py`, `decoders/b1_adaptive.py` | Mayssam |
| `live/` (`stream.py`, `dashboard.py`) | Mayssam |
| `operator_id/` | Mayssam |
| `protocol/` | Mayssam |
| `adaptation/`, `decoders/b2_hsmm/`, `decoders/m3_lm/` | bonus, TBD |
| `docs/`, `report/`, `README.md`, `requirements.txt`, `pytest.ini`, `.gitignore` | shared |

Tasks (7 each, plus 2 shared days):

- **Mayssam:** (1) hardware with Youssef: button + buzzer wiring, ~700 Hz tone firmware; (2) DSP front
  end: Goertzel tone tracking, band-pass, gain control, envelope, durations; (3) recording session
  (~10 min per keyer); (4) baselines B0 (fixed threshold) and B1 (adaptive k-means); (5) live pipeline:
  real-time streaming, low latency; (6) operator ID: fist features, XGBoost, unknown flag, t-SNE;
  (7) live dashboard.
- **Youssef:** (1) hardware with Mayssam: key-logging firmware + laptop recorder; (2) repo, data
  formats, fist simulator; (3) label alignment (cross-correlation) + dataset loader; (4) decoder M1
  (durations, BiGRU + CTC); (5) decoder M2 (spectrogram, CNN + GRU + CTC) on recorded files; (6) noise
  experiments E1–E3; (7) bonus if ahead: language model, live adaptation.
- **Both:** day 7 plug M2 and operator ID into the live pipeline and fix bugs; day 8 report + 2
  rehearsals.

## 8-day plan

| Day | Mayssam | Youssef |
|---|---|---|
| 1 | Wiring + ~700 Hz tone firmware | Contract v2, key-logging firmware, recorder, fist simulator v1 |
| 2 | DSP front end | Label alignment + dataset loader |
| 3 | Recording session (10 keyers × ~10 min) | Alignment of the recordings → **G1 / tag v0.1-g1: labelled data** |
| 3–4 | Baselines B0, B1 | Decoder M1 |
| 4 | Live pipeline → **G2 / tag v0.2-g2: live demo with B1** | Decoder M2 on recorded files (4–5) |
| 5–6 | Operator ID | M2, then noise experiments E1–E3 |
| 6 | Dashboard → **G3 / tag v0.3-g3: build freeze** | E1–E3; bonuses only if ahead |
| 7 | **Both:** integration (M2 + operator ID into the live pipeline), bug fixing | |
| 8 | **Both:** report + 2 full demo rehearsals → **tag v1.0** | |

## Git workflow

- Remote: `origin` = `github.com/Mayssam-Hergli/Tiresias` (**public**), shared with Mayssam.
- `main` is shared and must always run: tests pass, nothing half-finished. The initial scaffold commit
  is Mayssam's `structure` (ad7af4b); **nobody commits directly to `main`** after it.
- Every part or feature lives on its own branch, created from an up-to-date `main`, named
  `feature/<feature-name>` in kebab-case. Bug fixes use `fix/<short-name>`.
- Youssef's planned branches: `feature/contracts`, `feature/keyer-logging`, `feature/recorder`,
  `feature/fist-simulator`, `feature/label-alignment`, `feature/dataset-loader`,
  `feature/decoder-m1`, `feature/decoder-m2`, `feature/noise-experiments`; if ahead
  `feature/language-model`, `feature/live-adaptation`.
- Branches for the parts originally Mayssam's (now built by Youssef too): `feature/keyer-tone`,
  `feature/dsp-frontend`, `feature/baselines`, `feature/live-pipeline`, `feature/operator-id`,
  `feature/dashboard`.
- Commits: small and frequent, Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`,
  `chore:`); the message says what and why.
- Before merging a branch into `main`: update it with the latest `main` (merge or rebase), resolve
  conflicts, run the full test suite, show Youssef a short summary of the changes. Merge only after
  Youssef says OK.
- Merging: through a GitHub pull request with a merge commit (one PR per feature, `gh pr create`), or
  `git merge --no-ff` locally if there is no remote. **Keep the branch after merging**: never
  delete a merged branch, on GitHub or locally (no `--delete-branch`, no `git push --delete`).
- Shared files change only through a PR (Youssef approves; Mayssam reviews when she can):
  `docs/data_format.md`, `docs/work_split.md`, `decoders/base.py`, `common/`,
  `firmware/keyer/keyer.ino`, `requirements.txt`, `pytest.ini`, `.gitignore`, `README.md`.
- Firmware: key logging and the serial protocol live in `firmware/keyer/key_log.h`; pins, tone
  constants and the tone functions in `keyer.ino`.
- Milestone tags on `main`: `v0.1-g1` (labelled data, end of day 3), `v0.2-g2` (live demo with B1,
  end of day 4), `v0.3-g3` (build freeze, end of day 6), `v1.0` (final, day 8).
- Never force-push to `main`, never rewrite shared history, never commit data, recordings, consent
  forms, the keyer code-to-name mapping or model checkpoints (`.gitignore` covers them).
- Feature branches may be pushed (and their PR opened) once tested. **Always ask Youssef before
  merging anything into `main`.**

**Rule: never change the data contract (docs/data_format.md) or merge into `main` without asking
Youssef first.**

## Environment

- Windows 11; Git Bash and PowerShell. `python` on PATH is only the Microsoft Store stub: use the venv.
- Python 3.11 venv in `.venv`, made with uv:
  `uv venv --python 3.11 .venv` then `uv pip install --python .venv -r requirements.txt`
  (installed so far: numpy, scipy, soundfile, sounddevice, pyserial, matplotlib, pandas, pytest,
  and torch 2.15 with CUDA via `uv pip install --python .venv torch --torch-backend=auto`; the
  laptop GPU is an RTX 5050, 8 GB).
- Tests: `.venv/Scripts/python -m pytest` from the repo root (`pytest.ini` puts the root on `sys.path`).
- CLIs run from the repo root as `python -m <package>.<module>`, e.g. `python -m sim.generate`.
- Firmware: `arduino-cli compile --fqbn esp32:esp32:esp32 firmware/keyer`. Installed core:
  `esp32:esp32` 4.0.0; the sketch uses the core ≥ 3.0 LEDC API (`ledcAttach`, `ledcWriteTone`).
- Dependencies live in `requirements.txt`. Do not add a package without asking Youssef.

## Coding conventions

- Every module starts with the header docstring used across the repo: Purpose / Owner / Inputs / Outputs.
- Python 3.11, `from __future__ import annotations`, type hints everywhere, small documented functions.
- Units follow the contract: times in **ms** on the audio timeline, audio `float32` in [−1, 1] at
  8 kHz (int16 PCM on disk), durations as `[(is_on, duration_ms), ...]`.
- Read and write data files only through `common/formats.py`; Morse knowledge only from `common/morse.py`.
- No hidden global state. Every random process takes a seed or an `np.random.Generator`.
- Prefer the simplest correct implementation: 8 days, not 8 weeks.
- Tests: pytest, `tests/test_<module>.py`; they must run without the ESP32 or a microphone (fake modes).
- No ML/PyTorch code before its planned day.
- If a spec looks wrong from a signal-processing or embedded point of view, say so before changing it.
