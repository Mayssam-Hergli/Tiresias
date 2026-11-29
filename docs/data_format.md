# Data contract

Both of us build against this file. If something here has to change, change it here first and tell the
other person.

## Audio

- WAV, **8 kHz, mono, 16-bit PCM**
- Time zero = first sample = recorder start (laptop clock)
- Front-end STFT: **20 ms window (160 samples), 5 ms hop (40 samples)** → 200 frames/s.
  The Goertzel frames, envelope and M2 spectrogram all use this framing.

## Key log

CSV, one row per serial event, in arrival order, header required:

| column | type | meaning |
|---|---|---|
| `event` | one of `press`, `release`, `heartbeat` | what the ESP32 sent |
| `t_esp_ms` | integer | ESP32 `millis()` when the event happened (ESP32 clock) |
| `t_laptop_ms` | float | when the line arrived, ms since recorder start (laptop clock) |

```csv
event,t_esp_ms,t_laptop_ms
heartbeat,10000,512.4
press,10984,1497.9
release,11045,1559.1
heartbeat,11000,1513.0
```

- The ESP32 sends a `heartbeat` periodically (proposed: every 1000 ms) with its own `millis()`.
- Per session, `alignment/align.py` fits `t_laptop = offset + (1 + drift) * t_esp` on the heartbeats
  (clock **offset and drift**), then maps press/release `t_esp_ms` onto the laptop/audio timeline.
  Serial latency only delays arrival, so the fit should favour the lowest-latency heartbeats.
- A remaining constant audio-input latency is removed by cross-correlating the key signal with the
  audio envelope.
- Synthetic sessions (`sim/`) write the same format; the simulator may add a fake offset/drift to test
  the alignment.

## Session metadata

JSON, one file per session:

| key | type | example |
|---|---|---|
| `keyer_id` | string | `"K03"` |
| `session_id` | string | `"S01"` |
| `condition` | one of `quiet`, `talking`, `music`, `far` | `"quiet"` |
| `text_keyed` | string | `"THE QUICK BROWN FOX"` |
| `mic` | string | `"laptop-internal"` |
| `distance_cm` | number | `50` |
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

## File naming

```
{keyer_id}_{session_id}_{condition}.wav
{keyer_id}_{session_id}_{condition}.csv
{keyer_id}_{session_id}_{condition}.json
```

Example: `K03_S01_quiet.wav`, `K03_S01_quiet.csv`, `K03_S01_quiet.json`.

Where they go:

- `data/raw/`: recorder output (wav + key-log csv + json)
- `data/aligned/`: output of `alignment/align.py`
- `data/synthetic/`: fist simulator output, same format (synthetic keyer IDs, e.g. `SIM0001`)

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

```csv
element,t_start_ms,t_end_ms
dot,1520.0,1581.0
gap_symbol,1581.0,1642.0
dash,1642.0,1820.0
```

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
`decode()` once with the whole input and `state=None`.

Output alphabet (CTC models, ~40 symbols): blank, space, `A`–`Z`, `0`–`9`, `/`, `?` (see
`decoders/base.py`, `CTC_VOCAB`).

## Keyer IDs and privacy

- Keyer IDs are anonymous codes: `K01`, `K02`, ...
- The code-to-name mapping is **never** stored in the repo (keep it offline, on paper or a private drive).
- Recordings and signed consent forms are never committed (see `.gitignore`).

## Serial protocol (firmware → recorder)

Line format is a proposal; adjust if the firmware does it differently.

- 115200 baud, one event per line, newline-terminated, ESP32 `millis()` as integer ms
- `P <millis>` press, `R <millis>` release, `H <millis>` heartbeat (proposed every 1000 ms)
- The recorder adds `t_laptop_ms` on arrival and writes the key-log CSV above
