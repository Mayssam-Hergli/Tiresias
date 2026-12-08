# TIRESIAS keyer: hardware and wiring plan

The full build sheet for the keyer: what it does, the parts, every connection pin by pin, where the
pins sit on the board, how to check the wiring before powering up, and the louder buzzer option.
Flashing and the first end-to-end test are in [README.md](README.md). Pin numbers come from the
constants at the top of [`keyer.ino`](keyer.ino): `BUTTON_PIN = 4`, `BUZZER_PIN = 25`.

## 1. What the prototype does

```
        hand
         │ presses
         ▼
   ┌───────────┐  GPIO 4   ┌──────────────────────┐  GPIO 25   ┌──────────────┐
   │ push      ├──────────►│        ESP32         ├───────────►│ passive      │ ~700 Hz tone
   │ button    │           │ - timestamps edges   │  700 Hz    │ buzzer       │))))))))))))))
   └───────────┘           │ - switches the tone  │  PWM       └──────────────┘      │
                           │ - logs over serial   │                                  │ air, ~50 cm
                           └──────────┬───────────┘                                  ▼
                                      │ USB cable: power + serial 115200 baud  ┌──────────┐
                                      └───────────────────────────────────────►│  laptop  │
                                        "E,<seq>,<t_us>,<state>"  key events   │ mic 8 kHz│
                                        "H,<t_us>"                heartbeats   │ recorder │
                                                                               └──────────┘
```

- While the button is held, the ESP32 drives the buzzer with a **700 Hz square wave** (LEDC PWM,
  10-bit, 50 % duty). The PWM runs from boot; a press only switches the duty between 50 % and 0 %.
- Every press and release fires a GPIO interrupt that timestamps it with the ESP32's µs clock
  (8 ms debounce lockout, the first edge's time is kept). `loop()` prints `E,<seq>,<t_us>,1` (press)
  or `E,<seq>,<t_us>,0` (release), plus `H,<t_us>` every second and a `# TIRESIAS keyer 0.2.0` banner.
- The laptop records the **microphone** (what the decoders hear) and the **serial log** (the labels)
  on one clock. The labels are used only for training and scoring: the decoders never see the
  serial line, only the sound that crossed the room.

So the hardware has exactly two external parts, the button (input) and the buzzer (output), and one
USB cable to the laptop, which powers the board and carries the log.

## 2. Bill of materials

| # | Part | Qty | Notes |
|---|---|---|---|
| 1 | ESP32 DevKit (ESP32-WROOM-32), "DOIT DevKit V1" 30-pin or "DevKitC" 38-pin | 1 | board `esp32:esp32:esp32` |
| 2 | USB cable, micro-USB or USB-C to match the board | 1 | must be a **data** cable, not charge-only |
| 3 | Momentary push button, tactile 12 × 12 mm (6 × 6 mm works) | 1 | normally open; a bigger cap is nicer to key on |
| 4 | **Passive** buzzer: 12 mm magnetic transducer or a KY-006 module | 1 | **not** an active buzzer, see §5 |
| 5 | Resistor 100 Ω, ¼ W | 1 | buzzer current limit |
| 6 | Breadboard (830 points, or two half boards) | 1 | |
| 7 | Jumper wires male-male (and female-female if wiring to the header pins directly) | ~6 | |
| | *Only for the louder option (§7):* | | |
| 8 | NPN transistor 2N2222 (or BC547, BC337) | 1 | |
| 9 | Resistor 1 kΩ | 1 | base resistor |
| 10 | Resistor 47 Ω | 1 | only for a low-resistance magnetic buzzer on 5 V |
| 11 | Diode 1N4148 (or 1N4007) | 1 | flyback, magnetic buzzers only |

Optional: a real straight Morse key with a 3.5 mm jack, wired in parallel with the button (§8).

## 3. Wiring plan, connection by connection (basic version)

This is the version to build first: no transistor, the GPIO drives the buzzer through 100 Ω.

| # | From (ESP32) | Board label | → | To | Notes |
|---|---|---|---|---|---|
| W1 | **GPIO 4** | `D4` / `G4` / `4` | → | push button, leg A | the key input |
| W2 | **GND** | `GND` | → | push button, leg B (diagonal to leg A) | no resistor: internal pull-up |
| W3 | **GPIO 25** | `D25` / `G25` / `25` | → | 100 Ω resistor, end 1 | the 700 Hz tone output |
| W4 | — | — | | 100 Ω resistor, end 2 → buzzer **(+)** | (+) = longer leg, or the `+` mark |
| W5 | **GND** | `GND` | → | buzzer **(−)** | |
| — | **USB port** | | → | laptop USB | power + serial; nothing else to connect |

**Not connected:** `3V3`, `VIN`/`5V`, `EN`, every other GPIO. Nothing needs an external supply.

Using a **KY-006 module** instead of a bare buzzer (3 pins: `S`, middle, `−`):

| From (ESP32) | → | KY-006 pin |
|---|---|---|
| **GPIO 25** through the 100 Ω resistor | → | `S` (signal) |
| **GND** | → | `−` |
| nothing | | middle pin: leave unconnected |

### Schematic

```
                ESP32 DevKit
             ┌───────────────┐
             │               │            push button (normally open)
             │        GPIO 4 ├──────────────o   o──────────────┐
             │               │  (internal pull-up to 3.3 V,     │
             │               │   reads LOW when pressed)        │
             │               │                                  │
             │               │      100 Ω        passive buzzer │
             │       GPIO 25 ├────/\/\/\/───────(+)  )))  (−)───┤
             │               │                                  │
             │           GND ├──────────────────────────────────┘  common ground
             │               │
             │      USB port ├═══════════ laptop (power + serial 115200)
             └───────────────┘
```

### Electrical check of the basic version

- **Button:** GPIO 4 has the ESP32's internal pull-up (~45 kΩ to 3.3 V, enabled by
  `pinMode(BUTTON_PIN, INPUT_PULLUP)`). Released = HIGH, pressed = LOW (shorted to GND). Current
  when pressed: 3.3 V / 45 kΩ ≈ 0.07 mA.
- **Buzzer:** a 12 mm magnetic buzzer has a coil of about 16–42 Ω. Peak current ≈ 3.3 V / (100 Ω +
  16 Ω) ≈ 28 mA at most, less in practice because the pin's own output resistance adds to it, and
  the average is half that (50 % duty). The ESP32 absolute maximum is 40 mA per pin, so 100 Ω is the
  smallest resistor to use; if in doubt use **150 Ω** (≈ 20 mA, slightly quieter). A piezo passive
  buzzer draws almost nothing; keep the 100 Ω anyway, it limits the charging spikes of the piezo.
- **Do not** add a debounce capacitor on the button. With the 45 kΩ pull-up, 100 nF would slow the
  release edge by several ms and shift every timestamp; the firmware already debounces (8 ms lockout
  that keeps the first edge's time, so durations are not biased).

## 4. Where the pins are on the board

Board seen from the top, antenna (metal can) at the top, USB connector at the bottom. Clones vary:
**always trust the silkscreen labels printed next to the pins**, not the position alone.

### DOIT ESP32 DevKit V1 (30 pins)

```
                 ┌──────────────────┐
                 │   [ antenna ]    │
        EN   ─  1│                  │1  ─ D23
        VP   ─  2│  (GPIO 36)       │2  ─ D22
        VN   ─  3│  (GPIO 39)       │3  ─ TX0
        D34  ─  4│                  │4  ─ RX0
        D35  ─  5│                  │5  ─ D21
        D32  ─  6│                  │6  ─ D19
        D33  ─  7│                  │7  ─ D18
  ★ D25 ──────  8│  buzzer via 100 Ω│8  ─ D5
        D26  ─  9│                  │9  ─ TX2
        D27  ─ 10│                  │10 ─ RX2
        D14  ─ 11│                  │11 ───── D4 ★  button leg A
        D12  ─ 12│                  │12 ─ D2
        D13  ─ 13│                  │13 ─ D15
  ★ GND ────── 14│  buzzer (−)      │14 ───── GND ★  button leg B
        VIN  ─ 15│                  │15 ─ 3V3
                 │     [ USB ]      │
                 └──────────────────┘
```

Neat layout: buzzer on the **left** side (D25 + left GND, pins 8 and 14), button on the **right**
side (D4 + right GND, pins 11 and 14). The two GND pins are connected inside the board.

### ESP32-DevKitC (38 pins)

```
        3V3  ─  1                     1  ─ GND
        EN   ─  2                     2  ─ GPIO 23
        VP   ─  3                     3  ─ GPIO 22
        VN   ─  4                     4  ─ TX
        34   ─  5                     5  ─ RX
        35   ─  6                     6  ─ GPIO 21
        32   ─  7                     7  ─ GND
        33   ─  8                     8  ─ GPIO 19
  ★ 25  ──────  9  buzzer via 100 Ω   9  ─ GPIO 18
        26   ─ 10                    10  ─ GPIO 5
        27   ─ 11                    11  ─ GPIO 17
        14   ─ 12                    12  ─ GPIO 16
        12   ─ 13                    13 ───── GPIO 4 ★  button leg A
  ★ GND ────── 14  buzzer (−)         14  ─ GPIO 0
        13   ─ 15                    15  ─ GPIO 2
        SD2  ─ 16                    16  ─ GPIO 15
        SD3  ─ 17                    17  ─ SD1
        CMD  ─ 18                    18  ─ SD0
        5V   ─ 19                    19  ─ CLK
```

On the 38-pin board, take the button's GND from right pin 1 or right pin 7.

### Breadboard tip

An ESP32 DevKit is wide: straddling the centre trench of one breadboard leaves at most one free hole
per pin. Either put the board across **two breadboards side by side**, or plug female-to-male jumper
wires straight onto the header pins and keep the button and buzzer on their own breadboard.

## 5. Identify the parts before wiring

### Passive or active buzzer?

The firmware needs a **passive** buzzer: it makes the 700 Hz itself. An active buzzer has its own
oscillator and beeps at its fixed pitch (usually 2–4 kHz), outside the 400–1200 Hz band the DSP
front end searches, so nothing would be decoded.

| Test | Passive (correct) | Active (wrong) |
|---|---|---|
| Bottom | open, green PCB visible | sealed with black resin |
| Touch it briefly to 3.3 V and GND | one click only | continuous beep |
| Multimeter, Ω between its legs | ~16–42 Ω (magnetic) or open/MΩ (piezo) | not meaningful (electronics inside) |
| Legs | same length or marked `+` | longer leg `+`, often a sticker "remove after washing" |

Magnetic or piezo (both are passive): a reading of **16–42 Ω** means magnetic (needs the flyback
diode in §7); an open circuit means piezo (no diode needed).

### Which legs of a 4-leg push button?

A 4-leg tactile button has its legs connected in two pairs; the pairs are only joined when it is
pressed. The safe rule: **use two diagonally opposite legs** (W1 on one corner, W2 on the opposite
corner): they are always on different sides of the switch. To check with a multimeter in continuity
mode: the two legs must beep **only while the button is pressed**.

```
   leg A ●───────● (same pair as A)        top view
         │  [  ] │                         wire GPIO 4 to leg A,
         │  [  ] │                         GND to leg B (diagonal)
         ●───────● leg B
```

## 6. Check before powering up, then first power-up

With the USB cable **unplugged**, multimeter in continuity / Ω mode:

| Check | Expected |
|---|---|
| `3V3` ↔ `GND` | no short (no beep) |
| `VIN`/`5V` ↔ `GND` | no short |
| `D4` ↔ `GND`, button released | open (no beep) |
| `D4` ↔ `GND`, button pressed | short (beep) |
| `D25` ↔ `GND` | about 100 Ω + buzzer coil (116–142 Ω magnetic, open for piezo) |
| `D25` ↔ `D4` | open: the two wires do not touch |

Then plug the USB cable into the laptop:

1. Windows needs the USB-serial driver of the board's chip: **CP210x** (Silicon Labs) or **CH340**
   (WCH). `arduino-cli board list` should show a `COMx` port; if not, install the driver or try a
   different cable (charge-only cables show no port at all).
2. Flash and open the serial monitor as in [README.md](README.md) (`compile`, `upload -p COMx`,
   `monitor -p COMx -c baudrate=115200`).
3. Expected: `# TIRESIAS keyer 0.2.0`, an `H,...` line every second, and on each press the buzzer
   sounds with `E,<n>,<µs>,1`, on release `E,<n+1>,<µs>,0`.

| Symptom | Likely cause |
|---|---|
| no `COMx` port | charge-only cable, or missing CP210x / CH340 driver |
| `H` lines but no `E` lines | button on the wrong pin, or both wires on the same leg pair |
| `E` lines but no sound | buzzer wiring, buzzer polarity, or an active buzzer |
| constant `E` lines with the button untouched | GPIO 4 floating: wire loose, or button wired to 3V3 instead of GND |
| `# resync` lines | the button bounces longer than 8 ms: raise `DEBOUNCE_MS` (keep it < 30 ms) |
| sound very quiet | normal for 700 Hz on a small buzzer, see §7 |
| board resets when pressing | button wired to `EN`, not `D4` |

## 7. Louder option: NPN transistor driver

A passive buzzer is loudest at its resonance (2–4 kHz); at 700 Hz it is much quieter than its
datasheet says, and 3.3 V / ~25 mA from a GPIO is not much. If the decoders struggle at 50 cm (the
alignment step reports a low `corr`), drive the buzzer from 5 V through a transistor. The firmware
does not change: GPIO 25 HIGH turns the transistor on exactly as it turned the buzzer on.

| # | From | → | To | Notes |
|---|---|---|---|---|
| T1 | **GPIO 25** | → | 1 kΩ resistor → transistor **base (B)** | base current ≈ (3.3 − 0.7) V / 1 kΩ ≈ 2.6 mA |
| T2 | transistor **emitter (E)** | → | **GND** | |
| T3 | transistor **collector (C)** | → | buzzer **(−)** | |
| T4 | buzzer **(+)** | → | 47 Ω resistor → **`VIN` / `5V`** pin | 5 V from USB; 47 Ω keeps a 16 Ω coil under ~80 mA |
| T5 | diode 1N4148 **cathode** (striped end) | → | buzzer **(+)** | flyback diode across the buzzer, magnetic buzzers only |
| T6 | diode 1N4148 **anode** | → | buzzer **(−)** / collector | |
| — | button | | unchanged | GPIO 4 and GND as in §3 |

The 100 Ω resistor of the basic version is **removed** in this option.

```
   VIN / 5V ──── 47 Ω ────┬──────────────┐
                          │             ─┴─  1N4148, cathode (stripe) up
                     buzzer (+)          ▲
                       )))               │
                     buzzer (−)          │
                          ├──────────────┘
                          │ C
   GPIO 25 ── 1 kΩ ─── B ─┤   NPN 2N2222 / BC547
                          │ E
   GND ───────────────────┘
```

- **Pinout of the transistor:** it differs between parts. Flat face towards you, legs down:
  2N2222A in TO-92 is usually **E-B-C**, BC547 / BC337 are **C-B-E**. Check the datasheet of the
  exact part, or the diode test of a multimeter (B→E and B→C both conduct ~0.6–0.7 V).
- With a **piezo** buzzer, leave out the diode and the 47 Ω; it then works from 5 V directly.
- **Never** connect 5 V to any GPIO: ESP32 pins are 3.3 V only.

## 8. Optional: a real straight key

A real Morse key keys more naturally than a tactile button (a better "fist" for operator ID). Wire it
**in parallel** with the button, same two nets: key contact 1 → **GPIO 4**, key contact 2 → **GND**.
With a 3.5 mm jack: **tip → GPIO 4**, **sleeve → GND**, ring unconnected. The firmware sees no
difference. Use only a key with clean contacts (a bouncy key shows as `# resync` lines).

## 9. Pins not to use

If the button or buzzer must move (change `BUTTON_PIN` / `BUZZER_PIN` in `keyer.ino`), avoid:

| Pins | Why |
|---|---|
| GPIO 6–11 (`SD0`–`SD3`, `CMD`, `CLK`) | wired to the on-board flash: the board stops working |
| GPIO 0, 2, 5, 12, 15 | strapping pins read at boot; a held button there can stop the board from booting |
| GPIO 34, 35, 36 (`VP`), 39 (`VN`) | input only and **no internal pull-up**: not for the buzzer, and the button would need an external 10 kΩ pull-up |
| GPIO 1, 3 (`TX0`, `RX0`) | the USB serial port that carries the key log |

Good alternatives: GPIO 13, 14, 16–19, 21–23, 25–27, 32, 33 (any of them can be the button or the
buzzer).

## 10. Placement for recording

- Keyer on the table, **buzzer facing the laptop microphone, 50 cm away** (measure it; it goes into
  `--distance-cm`). Do not cover the buzzer's hole.
- Keep the USB cable plugged into the **same laptop** that records: it powers the board and gives
  the labels.
- The protocol for the 10 keyers is in [protocol/recording_protocol.md](../../protocol/recording_protocol.md).
