# Data contract

Both of us build against this file. If something here has to change, change it here first and tell the
other person.

Shared code that implements this file (changes only through a PR that both of us approve):

- `common/morse.py`: ITU Morse table, text ↔ elements, PARIS timing, CTC vocabulary
- `common/formats.py`: read / write / validate every file format below
- `decoders/base.py`: the `decode()` interface

## Audio

- WAV, **8 kHz, mono, 16-bit PCM**. In Python, audio is `float32` in [−1, 1].
- Time zero = first sample = recorder start (laptop clock)
- Tone: the real keyer plays `TONE_HZ` = 700 Hz; synthetic sessions use 500–1000 Hz (with slow drift).
  The front end must find the tone anywhere in **400–1200 Hz**.
- Front-end STFT: **20 ms window (160 samples), 5 ms hop (40 samples)** → 200 frames/s.
  The Goertzel frames, envelope and M2 spectrogram all use this framing:
  - frame `i` covers samples `[40·i, 40·i + 160)`: it is centred at `t = 5·i + 10` ms, and a file of
    `N` samples has `1 + (N − 160) // 40` frames
  - `dsp.frontend.stft()`: Hann window, FFT size 256 (zero-padded), returns `20·log10(|X| + 1e-6)`
    with shape `(129, n_frames)`, 0–4000 Hz in 31.25 Hz bins. M2 uses bins 13–38 (406–1188 Hz).

## Key log

CSV, one row per serial event, in arrival order, header required:

| column | type | meaning |
|---|---|---|
| `event` | one of `press`, `release`, `heartbeat` | what the ESP32 sent |
| `t_esp_ms` | float (µs resolution) | ESP32 clock when the event happened; for press/release, the time of the **first** edge |
| `t_laptop_ms` | float | when the line arrived, ms since recorder start (laptop clock) |

```csv
event,t_esp_ms,t_laptop_ms
heartbeat,10000.012,512.4
press,10984.311,1497.9
release,11045.870,1559.1
heartbeat,11000.009,1513.0
```

- The ESP32 sends a `heartbeat` every 1000 ms with its own clock.
- `t_laptop_ms` = (`time.perf_counter()` when the line arrived − `time.perf_counter()` time of the
  first audio sample) × 1000. Lines that arrived before the first audio sample are negative.
- `press` and `release` strictly alternate (the firmware guarantees it).
- Per session, `alignment/align.py` fits `t_laptop = offset + (1 + drift) * t_esp` on the heartbeats
  (clock **offset and drift**), then maps press/release `t_esp_ms` onto the laptop/audio timeline.
  Serial latency only delays arrival, so the fit should favour the lowest-latency heartbeats.
- A remaining constant audio-input latency is removed by cross-correlating the key signal with the
  audio envelope.
- Synthetic sessions (`sim/`) write the same format; the simulator may add a fake offset/drift to test
  the alignment.

## Session metadata

JSON, one file per session. Required keys:

| key | type | example |
|---|---|---|
| `keyer_id` | string | `"K03"` |
| `session_id` | string | `"S01"` |
| `condition` | one of `quiet`, `talking`, `music`, `far`, `sim` | `"quiet"` |
| `text_keyed` | string | `"THE QUICK BROWN FOX"` |
| `mic` | string | `"laptop-internal"` (`"synthetic"` for `sim`) |
| `distance_cm` | number, or `null` for `sim` | `50` |
| `date` | string, ISO 8601 | `"2026-12-02"` |

```json
{
  "keyer_id": "K03",
  "session_id": "S01",
  "condition": "quiet",
  "text_keyed": "THE QUICK BROWN FOX",
  "mic": "laptop-internal",
  "distance_cm": 50,
  "date": "2026-12-02"
}
```

Optional keys. Readers ignore keys they do not know; validators check only the required keys and the
types of the optional keys below.

| key | written by | meaning |
|---|---|---|
| `sample_rate` | recorder, sim | always `8000` |
| `native_sample_rate` | recorder | mic rate before resampling to 8 kHz |
| `input_device` | recorder | sounddevice name of the microphone |
| `serial_port` | recorder | e.g. `"COM5"`, or `"fake"` in `--fake-serial` mode |
| `firmware_version` | recorder | from the `# TIRESIAS keyer <version>` line, `"unknown"` if never seen |
| `duration_s` | recorder, sim | audio length in seconds |
| `n_press`, `n_release`, `n_heartbeat` | recorder | rows written to the key log |
| `n_malformed_lines`, `n_lost_events` | recorder | serial lines skipped; gaps in the firmware sequence numbers |
| `notes` | recorder | free text |
| `fist`, `clock`, `channel`, `seed` | sim | every sampled simulator parameter: fist profile, fake clock, tone + noise + impairments (including `snr_db`) |
| `alignment` | `align.py`, sim | only in `aligned/{base}.json`: `method`, `offset_ms`, `drift_ppm`, `lag_ms`, `residual_ms` |

## File naming

```
{keyer_id}_{session_id}_{condition}.wav
{keyer_id}_{session_id}_{condition}.csv
{keyer_id}_{session_id}_{condition}.json
```

Example: `K03_S01_quiet.wav`, `K03_S01_quiet.csv`, `K03_S01_quiet.json`.
A retake gets a new `session_id`; the recorder never overwrites existing files.

Where they go:

- `data/raw/`: recorder output (wav + key-log csv + json)
- `data/aligned/`: output of `alignment/align.py`: `{base}.csv` (aligned labels) and `{base}.json`
  (the session metadata plus `alignment`). A labelled session = `raw/{base}.wav` + `aligned/{base}.csv`
  + `aligned/{base}.json`.
- `data/synthetic/`: fist simulator output, same layout as `data/`: `data/synthetic/raw/` and
  `data/synthetic/aligned/` (exact labels, `alignment.method = "exact"`), plus
  `data/synthetic/manifest.csv` (one row per session: `base, keyer_id, wpm, snr_db, waveform,
  impairments, text_keyed`). Synthetic keyer IDs `SIM0001`, `SIM0002`, ..., condition `sim`, e.g.
  `SIM0001_S01_sim.wav`.
- `data/noise/`: background recordings (babble, music, room noise) for the simulator and E1–E3; any
  WAV, resampled to 8 kHz mono on load.

## Aligned labels (output of `alignment/align.py`)

CSV, one row per element, in time order, times on the audio timeline (ms since first sample):

| column | type | meaning |
|---|---|---|
| `element` | one of `dot`, `dash`, `gap_symbol`, `gap_letter`, `gap_word` | |
| `t_start_ms` | float | start time |
| `t_end_ms` | float | end time |

- `gap_symbol`: gap between dots/dashes inside one letter (nominally 1 unit)
- `gap_letter`: gap between letters (nominally 3 units)
- `gap_word`: gap between words (nominally 7 units)
- Rows are contiguous (each `t_start_ms` equals the previous `t_end_ms`), marks and gaps alternate,
  and the first and last rows are marks (`dot`/`dash`): silence before the first and after the last
  element is not labelled. Every row has `t_end_ms > t_start_ms`.
- The text these labels spell (`common/morse.py`) is the training/scoring target. `text_keyed` is
  what the keyer was asked to send; a real keyer's mistakes can make the two differ.

```csv
element,t_start_ms,t_end_ms
dot,1520.0,1581.0
gap_symbol,1581.0,1642.0
dash,1642.0,1820.0
```

## SNR definition (simulator and experiments E1–E3)

`SNR_dB = 10·log10(P_tone / P_noise)`

- `P_tone`: mean power of the received tone alone (after fading and echo, before noise is added),
  over the key-down (`dot`/`dash`) samples of the labels.
- `P_noise`: mean power of the added broadband noise (white or pink) over the whole file, full
  0–4 kHz band.
- Other impairments are not part of `P_noise`; each has its own level relative to `P_tone`
  (interfering Morse signal, babble, clicks), stored in the metadata `channel`.
- For a real recording, `P_tone` is estimated as mean power over key-down samples minus mean power
  over key-up samples.
- A ~100 Hz tone filter keeps 1/40 of the white-noise power, so the in-band SNR is ≈ 16 dB higher than
  this full-band figure: −15 dB is still decodable after filtering.

## `decode()` interface

Every decoder exposes the same function, so B1, M1 and M2 (and B0, plus stretch B2/M3) plug into
`live/stream.py` and `eval/` interchangeably. Defined in `decoders/base.py`.

```python
text, state = decode(audio_or_durations, state)
```

| | |
|---|---|
| `audio_or_durations` | a new chunk of audio (`np.ndarray`, 8 kHz mono float32) for audio decoders (M2, M3), **or** a list of new durations `[(is_on, duration_ms), ...]` from `dsp/durations.py` for duration decoders (B0, B1, B2, M1) |
| `state` | whatever the decoder returned last call; `None` on the first call (the decoder then initializes itself) |
| `text` | characters **newly** decoded by this call (may be `""`) |
| returned `state` | pass it to the next call; holds buffers, speed estimates, GRU hidden state, loaded model, etc. |

Each decoder module also sets `INPUT_KIND = "audio"` or `"durations"` and provides
`init_state(**config)` for explicit configuration (e.g. checkpoint path). Offline evaluation calls
`decode()` once with the whole input and `state=None`. Recorded and synthetic files end with at least
1 s of silence after the last element, so that single call returns the whole text.

Output alphabet (CTC models, 43 symbols, fixed order, index = position): `0` blank, `1` space,
`2–27` `A`–`Z`, `28–37` `0`–`9`, `38` `.`, `39` `,`, `40` `?`, `41` `/`, `42` `=` (`CTC_VOCAB` in
`common/morse.py`, re-exported by `decoders/base.py`). Every decoder outputs only these characters,
uppercase, with single spaces between words.

## Operator ID entry point (proposal, Mayssam to confirm)

Used by `live/stream.py` and `eval/e6_identification.py`:

```python
keyer_id, confidence = operator_id.identify(durations, model)
```

- `durations`: `[(is_on, duration_ms), ...]` as produced by `dsp/durations.py` (about 60 elements or
  more for a stable answer)
- `model`: the trained model object, loaded from a model file by a loader in `operator_id/`
- returns an enrolled keyer ID or `"unknown"` (`operator_id.unknown.UNKNOWN`), and a confidence in
  [0, 1]

## Keyer IDs and privacy

- Keyer IDs are anonymous codes: `K01`, `K02`, ...
- The code-to-name mapping is **never** stored in the repo (keep it offline, on paper or a private drive).
- Recordings and signed consent forms are never committed (see `.gitignore`). The GitHub repo is public.

## Serial protocol (firmware → recorder)

115200 baud, 8N1, one ASCII line per message, `\n`-terminated:

| line | meaning |
|---|---|
| `E,<seq>,<t_us>,<state>` | key event: `seq` = 0, 1, 2, ... (a gap means lost events); `t_us` = ESP32 time in µs at the **first** edge; `state` 1 = press (key down), 0 = release |
| `H,<t_us>` | heartbeat, every 1000 ms |
| `# ...` | comment / debug, ignored by parsers; at boot and every 10 s: `# TIRESIAS keyer <version>` |

- `t_us` = `esp_timer_get_time()`: the same clock as `micros()`, but 64-bit, so it never wraps
  (the 32-bit `micros()` wraps after 71.6 min).
- Debounce: after an edge, further edges are ignored for 8 ms, and the event keeps the first edge's
  time. Press and release always alternate.
- The recorder maps `E,…,1` → `press`, `E,…,0` → `release`, `H` → `heartbeat`, sets
  `t_esp_ms = t_us / 1000`, adds `t_laptop_ms`, and writes the key-log CSV above. Malformed lines are
  counted and skipped, never fatal.
- Pins and tone (`BUTTON_PIN`, `BUZZER_PIN`, `TONE_HZ`) are the constants at the top of
  `firmware/keyer/keyer.ino` and the tone functions are Mayssam's; key logging and this protocol are
  Youssef's.

## Changelog

- v2 (Youssef, `feature/contracts`): serial protocol fixed (µs timestamps, sequence numbers, comment
  lines); `t_esp_ms` is a float; exact `t_laptop_ms` definition; exact STFT framing and size; tone
  range; `sim` condition and optional metadata keys; synthetic folder layout and `data/noise/`;
  aligned-label rules and `aligned/{base}.json`; SNR definition; CTC vocabulary (43 symbols, adds
  `.` `,` `=`); end-of-input rule; operator ID entry point (proposal); shared helpers in `common/`.
- v1 (Mayssam, `structure` commit): initial contract.
