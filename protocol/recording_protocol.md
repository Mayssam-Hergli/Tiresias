# Recording protocol

Owner: Mayssam (written by Youssef). Goal: **10 keyers × ~10 min** of labelled keying for gate G1
(tag `v0.1-g1`). Every command runs from the repo root with the venv's Python.

## 1. Purpose

Real recordings test the decoders on people they never saw (all models are trained on simulated
keying only: experiment E4), and give operator identification real fists to tell apart (E6). The
ESP32 logs every press and release, so each recording labels itself; the decoders only ever hear
the audio.

## 2. Equipment

- ESP32 keyer with button and buzzer, firmware ≥ 0.2.0 (wiring and flashing: `firmware/keyer/README.md`)
- Laptop with this repo, its microphone (or a USB microphone), the USB cable to the ESP32
- A quiet room, a table, a tape measure; printed copies of the texts (section 5) and a Morse chart
- For the other conditions: a phone playing music, two or three people who can talk nearby

## 3. Setup and pre-checks (once, ~10 min)

1. Keyer on the table, buzzer facing the laptop, **50 cm** from the microphone (measure it).
2. Find the ports and devices:
   `arduino-cli board list` (ESP32 port, e.g. `COM5`) and `python -m recorder.record --list-devices`
   (default microphone is marked `*`).
3. Check the serial log (`arduino-cli monitor -p COM5 -c baudrate=115200`, then close it).
4. Test recording and labelling, not part of the dataset:
   ```
   python -m recorder.record --keyer K99 --session S01 --condition quiet --text "PARIS PARIS" --distance-cm 50 --port COM5 --seconds 30 --root data/hwtest
   python -m alignment.align K99_S01_quiet --root data/hwtest
   ```
   Good: heartbeats ≈ 30, 0 lost events; alignment `corr` > 0.5, tone near 700 Hz, `text CER 0.0%`.
5. Live check: `python -m live.stream --decoder b1` and key a few letters.

## 4. Conditions and sessions per keyer

| Session | Condition | Length | What changes |
|---|---|---|---|
| `S01` | `quiet` | 5 min | nobody talks, no music |
| `S02` | `talking` | 2.5 min | two or three people talk normally 1–2 m away |
| `S03` | `music` | 2.5 min | music from a phone at a normal level, 1–2 m away |
| `S04` (optional) | `far` | 2 min | microphone at 2 m (`--distance-cm 200`) |

A retake gets the next free session number (the recorder never overwrites). Keyer IDs are
`K01` … `K10` in the order people come.

## 5. Texts to key

Print both texts large. Speed does not matter: key comfortably, mistakes are fine (the labels follow
what was actually keyed).

- **Text A, fixed (same for every keyer, for operator ID)**, keyed at the start of S01:
  `CQ CQ DE TIRESIAS = ASSLEMA INSAT TUNIS = THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG = RST 599 73`
- **Text B, free**: keep going through this list for the rest of each session:
  `HELLO WORLD = QTH TUNIS = NAME K03 = PSE QSL TNX 73 = MORSE CODE RADIO SIGNAL NOISE = 3V8SS DE 3V5AB = 12345 67890 = WATER SUN SEA CITY NIGHT LIGHT = SOS SOS`

Pass the text the keyer will send as `--text` (for S01 the whole of Text A then Text B; alignment only
uses it as a hint, so it does not matter if they stop early).

## 6. Session procedure (~15 min per keyer)

1. Consent form signed **before** anything (`protocol/consent_form.md`); write the keyer's name next
   to their code **on paper only**.
2. Two minutes of practice with the Morse chart (not recorded).
3. For each session (example for K03):
   ```
   python -m recorder.record --keyer K03 --session S01 --condition quiet --text "<text A + B>" --distance-cm 50 --port COM5 --seconds 300
   python -m alignment.align K03_S01_quiet
   ```
   Read the summaries: **0 lost events**, heartbeats ≈ seconds, alignment without warnings (if
   `corr` < 0.5 or the CER is very high, check the buzzer was audible and record a retake).
4. Change the condition, record `S02`, `S03` (and `S04`) the same way.

## 7. Data handling

- Files land in `data/raw/` (audio, key log, metadata) and `data/aligned/` (labels). `data/` is
  gitignored: **never commit recordings**.
- The code-to-name list stays on paper / a private drive, never in the repo (the repo is public).
- Copy `data/raw/` to a private drive at the end of the day.

## 8. After the session (labelled data → G1)

```
python -m alignment.align --all                    # labels for every session (prints warnings to check)
python -m operator_id.train --root data            # operator model -> checkpoints/operator_id.pkl
python -m eval.e4_sim_to_real                      # decoders on the real keyers
python -m eval.e6_identification                   # operator ID accuracy and unknown-keyer EER
```

Then tag `v0.1-g1` on `main`.

## 9. Checklist

- [ ] Firmware flashed, buzzer audible, serial log shows `H` lines
- [ ] Test recording K99 aligned with `corr` > 0.5
- [ ] Texts printed, Morse chart, tape measure
- [ ] Consent signed before each keyer
- [ ] Each session: 0 lost events, alignment without warnings
- [ ] `data/raw/` backed up privately; name list kept offline
