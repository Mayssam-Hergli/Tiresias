/*
 * TIRESIAS keyer firmware (ESP32).
 *
 * Purpose: read a push button with debounce, play a ~700 Hz tone on a passive
 *          buzzer while it is held, log press/release times over serial, and
 *          send periodic clock heartbeats so the laptop can fit offset + drift.
 * Owner:   Mayssam (pins, tone) + Youssef (key logging, serial protocol: key_log.h)
 *
 * Inputs:  push button on BUTTON_PIN (INPUT_PULLUP, active LOW).
 * Outputs: PWM square wave ~700 Hz on BUZZER_PIN (ledcWriteTone);
 *          serial lines, 115200 baud (see docs/data_format.md and key_log.h):
 *            "E,<seq>,<t_us>,<state>"  key event, state 1 = press, 0 = release
 *            "H,<t_us>"                heartbeat, every HEARTBEAT_MS
 *            "# ..."                   comment / version banner
 *
 * Note: ESP32 Arduino core 3.x uses ledcAttach(pin, freq, resolution) and
 *       ledcWriteTone(pin, freq); core 2.x uses channels (ledcSetup,
 *       ledcAttachPin, ledcWriteTone(channel, freq)). Pick one and note it here.
 *       Key logging needs core >= 3.0; compiled with esp32:esp32 4.0.0.
 */

const int      BUTTON_PIN   = 4;     // TODO: confirm wiring
const int      BUZZER_PIN   = 25;    // TODO: confirm wiring
const uint32_t TONE_HZ      = 700;
const uint32_t DEBOUNCE_MS  = 8;     // lockout only, the first edge's time is kept; < 30 ms dot at 40 WPM
const uint32_t HEARTBEAT_MS = 1000;
const uint32_t SERIAL_BAUD  = 115200;

const char*    FIRMWARE_VERSION = "0.1.0";
const uint32_t BANNER_MS        = 10000;  // repeat the version line for late-opened ports

// ---------------------------------------------------------------- tone (Mayssam)

void setupTone() {
  // TODO: attach the LEDC PWM to BUZZER_PIN
}

void toneOn() {
  // TODO: ledcWriteTone(..., TONE_HZ)
}

void toneOff() {
  // TODO: ledcWriteTone(..., 0)
}

// ---------------------------------------------------------------- key logging (Youssef)

#include "key_log.h"

// Called for every logged edge, before its serial line is printed.
void onKeyChange(uint8_t state) {
  if (state) toneOn(); else toneOff();
}

// ---------------------------------------------------------------- main

void setup() {
  Serial.setTxBufferSize(1024);  // so printing never blocks loop() for long
  Serial.begin(SERIAL_BAUD);
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  setupTone();
  setupKeyLogging();
}

void loop() {
  serviceKeyLogging(onKeyChange);
}
