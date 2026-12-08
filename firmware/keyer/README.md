# TIRESIAS keyer: wiring, flashing, first test

ESP32 DevKit (ESP32-WROOM-32, board `esp32:esp32:esp32`) + push button + passive buzzer.
Pins and tone are the constants at the top of `keyer.ino`; key logging is in `key_log.h`.
**Full build sheet (parts, pin-by-pin wiring, board pinouts, checks, louder option): [WIRING.md](WIRING.md).**

## Wiring

| Part | Connect | Notes |
|---|---|---|
| Push button | one leg → **GPIO 4**, other leg → **GND** | no resistor: the internal pull-up is used |
| Passive buzzer (+) | **GPIO 25** through a **100 Ω** resistor | 3-pin modules (KY-006): `S` → GPIO 25, `-` → GND |
| Passive buzzer (−) | **GND** | |

Louder option, if the buzzer is too quiet from the pin: NPN transistor (2N2222 / BC547).
GPIO 25 → 1 kΩ → base, emitter → GND, collector → buzzer (−), buzzer (+) → 5V (`VIN`). If the
buzzer is magnetic (most "passive buzzers" are), add a 1N4148 diode across it, cathode on (+).

Do not move the button to GPIO 34–39 (no internal pull-up) or to the boot pins 0, 2, 5, 12, 15;
GPIO 6–11 are used by the flash. A passive buzzer is loudest near its resonance (2–4 kHz), so
700 Hz is quieter than its datasheet suggests; the contract needs the tone in 400–1200 Hz.

## Flash

```
arduino-cli board list                                    # find the port, e.g. COM5
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/keyer
arduino-cli upload  -p COM5 --fqbn esp32:esp32:esp32 firmware/keyer
```

If the upload stops at `Connecting....`, hold the board's **BOOT** button until it starts writing.

## Check the serial log

```
arduino-cli monitor -p COM5 -c baudrate=115200
```

Expected: `# TIRESIAS keyer 0.2.0` (repeated every 10 s), `H,<µs>` every second, and on each press
and release `E,<seq>,<µs>,1` / `E,<seq+1>,<µs>,0` while the buzzer sounds. Close the monitor
before recording: only one program can open the port.

- No `H` lines: wrong port, or the board is still in its bootloader (press `EN`).
- `# resync` lines: the button bounces for more than 8 ms (`DEBOUNCE_MS` in `keyer.ino`).
- `# ERROR: could not attach the tone PWM`: `BUZZER_PIN` is not a usable output pin.

## First end-to-end test (30 s, not part of the dataset)

```
python -m recorder.record --keyer K99 --session S01 --condition quiet --text "PARIS PARIS" --distance-cm 50 --port COM5 --seconds 30 --root data/hwtest
python -m alignment.align K99_S01_quiet --root data/hwtest
```

Good result: the recorder shows heartbeats and key events with 0 lost events, and the alignment
line shows `corr` above 0.5, a tone near 700 Hz and `text CER 0.0%` (if PARIS PARIS was keyed
cleanly).
