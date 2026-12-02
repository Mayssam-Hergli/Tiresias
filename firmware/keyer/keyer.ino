/*
 * TIRESIAS keyer firmware (ESP32).
 *
 * Purpose: read a push button with debounce, play a ~700 Hz tone on a passive
 *          buzzer while it is held, log press/release times over serial, and
 *          send periodic clock heartbeats so the laptop can fit offset + drift.
 * Owner:   Mayssam (pins, tone) + Youssef (key logging, serial protocol: key_log.h)
 *
 * Inputs:  push button on BUTTON_PIN (INPUT_PULLUP, active LOW).
 * Outputs: PWM square wave at TONE_HZ on BUZZER_PIN while the key is down;
 *          serial lines, 115200 baud (see docs/data_format.md and key_log.h):
 *            "E,<seq>,<t_us>,<state>"  key event, state 1 = press, 0 = release
 *            "H,<t_us>"                heartbeat, every HEARTBEAT_MS
 *            "# ..."                   comment / version banner
 *
 * Wiring and flashing: see firmware/keyer/README.md.
 * Uses the ESP32 Arduino core >= 3.0 LEDC API (ledcAttach / ledcWrite);
 * compiled with esp32:esp32 4.0.0.
 */

const int      BUTTON_PIN   = 4;     // button between GPIO 4 and GND (internal pull-up)
const int      BUZZER_PIN   = 25;    // passive buzzer (+) via 100 ohm, or an NPN driver; (-) to GND
const uint32_t TONE_HZ      = 700;
const uint32_t DEBOUNCE_MS  = 8;     // lockout only, the first edge's time is kept; < 30 ms dot at 40 WPM
const uint32_t HEARTBEAT_MS = 1000;
const uint32_t SERIAL_BAUD  = 115200;

const char*    FIRMWARE_VERSION = "0.2.0";
const uint32_t BANNER_MS        = 10000;  // repeat the version line for late-opened ports

// ---------------------------------------------------------------- tone

const uint8_t  TONE_RESOLUTION_BITS = 10;
const uint32_t TONE_DUTY_ON = 1u << (TONE_RESOLUTION_BITS - 1);  // 50 % duty: a square wave

// The PWM runs at TONE_HZ from boot; on/off only switches the duty cycle, so a
// key press never reprograms the timer (fast, and no half-configured state).
void setupTone() {
  if (!ledcAttach(BUZZER_PIN, TONE_HZ, TONE_RESOLUTION_BITS)) {
    Serial.print("# ERROR: could not attach the tone PWM to the buzzer pin\n");
  }
  ledcWrite(BUZZER_PIN, 0);
}

void toneOn() {
  ledcWrite(BUZZER_PIN, TONE_DUTY_ON);
}

void toneOff() {
  ledcWrite(BUZZER_PIN, 0);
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
