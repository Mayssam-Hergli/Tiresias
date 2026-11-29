/*
 * TIRESIAS keyer firmware (ESP32), stub.
 *
 * Purpose: read a push button with debounce, play a ~700 Hz tone on a passive
 *          buzzer while it is held, log press/release times over serial, and
 *          send periodic clock heartbeats so the laptop can fit offset + drift.
 * Owner:   Mayssam (tone) + Youssef (key logging)
 *
 * Inputs:  push button on BUTTON_PIN (INPUT_PULLUP, active LOW).
 * Outputs: PWM square wave ~700 Hz on BUZZER_PIN (ledcWriteTone);
 *          serial lines, 115200 baud (see docs/data_format.md):
 *            "P <millis>"  press
 *            "R <millis>"  release
 *            "H <millis>"  heartbeat, every HEARTBEAT_MS
 *
 * Note: ESP32 Arduino core 3.x uses ledcAttach(pin, freq, resolution) and
 *       ledcWriteTone(pin, freq); core 2.x uses channels (ledcSetup,
 *       ledcAttachPin, ledcWriteTone(channel, freq)). Pick one and note it here.
 */

const int      BUTTON_PIN   = 4;     // TODO: confirm wiring
const int      BUZZER_PIN   = 25;    // TODO: confirm wiring
const uint32_t TONE_HZ      = 700;
const uint32_t DEBOUNCE_MS  = 5;     // keep short: a dot at 30 WPM is 40 ms
const uint32_t HEARTBEAT_MS = 1000;  // TODO: confirm period
const uint32_t SERIAL_BAUD  = 115200;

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

// Returns the debounced button state (true = pressed).
bool readDebouncedButton() {
  // TODO: debounce; timestamp the FIRST edge, not the end of the debounce
  //       window, so durations are not biased
  return false;
}

// Writes one event line: kind is 'P', 'R' or 'H'.
void logEvent(char kind, uint32_t t_ms) {
  // TODO: Serial.print(kind); Serial.print(' '); Serial.println(t_ms);
}

// Sends 'H <millis>' every HEARTBEAT_MS (non-blocking).
void maybeSendHeartbeat(uint32_t now_ms) {
  // TODO
}

// ---------------------------------------------------------------- main

void setup() {
  Serial.begin(SERIAL_BAUD);
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  setupTone();
}

void loop() {
  // TODO: on state change -> toneOn()/toneOff() + logEvent('P'/'R', millis())
  // TODO: maybeSendHeartbeat(millis())
}
