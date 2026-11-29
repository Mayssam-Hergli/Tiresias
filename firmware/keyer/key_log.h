/*
 * TIRESIAS key logging and serial protocol (included by keyer.ino).
 *
 * Purpose: timestamp every debounced button edge with the ESP32 clock and
 *          print it, plus heartbeats and comment lines, in the serial
 *          protocol of docs/data_format.md.
 * Owner:   Youssef
 *
 * Inputs:  BUTTON_PIN edges (INPUT_PULLUP, active LOW); constants DEBOUNCE_MS,
 *          HEARTBEAT_MS, BANNER_MS, FIRMWARE_VERSION from keyer.ino.
 * Outputs: serial lines, '\n'-terminated:
 *            "E,<seq>,<t_us>,<state>"  key event, state 1 = press, 0 = release
 *            "H,<t_us>"                heartbeat, every HEARTBEAT_MS
 *            "# ..."                   comment; "# TIRESIAS keyer <version>" at
 *                                      boot and every BANNER_MS
 *          t_us = esp_timer_get_time(): the micros() clock, but 64-bit, so it
 *          does not wrap after 71.6 min like micros().
 *
 * Design: the GPIO interrupt only stores (seq, time, state) in a ring buffer;
 * loop() switches the tone and prints. After an accepted edge, further edges
 * are ignored for DEBOUNCE_MS and the event keeps the FIRST edge's time, so the
 * lockout does not bias durations. The ISR toggles the state instead of
 * reading the bouncing pin, so press/release always alternate; once the
 * lockout is over, loop() re-reads the pin and logs a corrective edge if one
 * was missed (followed by a "# resync" comment). Every accepted edge gets a
 * sequence number, even when the ring is full, so lost events show as gaps.
 */
#pragma once

#include <inttypes.h>
#include "esp_timer.h"

const int64_t  DEBOUNCE_US = (int64_t)DEBOUNCE_MS * 1000;
const uint32_t RING_SIZE   = 64;  // edges buffered between the ISR and loop()

struct KeyEdge {
  uint32_t seq;
  int64_t  t_us;
  uint8_t  state;  // 1 = press, 0 = release
};

// Shared between the ISR and loop(), always accessed under key_mux.
static portMUX_TYPE key_mux = portMUX_INITIALIZER_UNLOCKED;
static KeyEdge  ring[RING_SIZE];
static uint32_t ring_head = 0;       // next slot the ISR writes
static uint32_t ring_tail = 0;       // next slot loop() reads
static uint32_t next_seq = 0;        // every accepted edge gets one, even if dropped
static uint32_t dropped_edges = 0;   // ring buffer full
static int64_t  last_edge_us = -DEBOUNCE_US;
static uint8_t  key_state = 0;       // last logged state

// Stores one edge. Caller holds key_mux. Returns false if the ring is full.
static bool IRAM_ATTR pushEdgeLocked(int64_t t_us, uint8_t state) {
  uint32_t seq = next_seq++;
  if (ring_head - ring_tail >= RING_SIZE) {
    dropped_edges++;
    return false;
  }
  KeyEdge& slot = ring[ring_head % RING_SIZE];
  slot.seq = seq;
  slot.t_us = t_us;
  slot.state = state;
  ring_head++;
  return true;
}

// GPIO interrupt on every button edge: timestamp, debounce, store. No printing here.
static void IRAM_ATTR onButtonEdge() {
  int64_t now = esp_timer_get_time();
  portENTER_CRITICAL_ISR(&key_mux);
  if (now - last_edge_us >= DEBOUNCE_US) {
    last_edge_us = now;
    key_state ^= 1;  // the first edge after a quiet period is always a transition
    pushEdgeLocked(now, key_state);
  }
  portEXIT_CRITICAL_ISR(&key_mux);
}

// Takes the oldest buffered edge, if any.
static bool popEdge(KeyEdge& out) {
  bool ok = false;
  portENTER_CRITICAL(&key_mux);
  if (ring_tail != ring_head) {
    out = ring[ring_tail % RING_SIZE];
    ring_tail++;
    ok = true;
  }
  portEXIT_CRITICAL(&key_mux);
  return ok;
}

// After the lockout, makes the logged state match the pin (a missed edge, or
// the key held at boot). Returns true if a corrective edge was logged.
static bool resyncKeyState() {
  bool fixed = false;
  portENTER_CRITICAL(&key_mux);
  int64_t now = esp_timer_get_time();
  uint8_t pressed = (digitalRead(BUTTON_PIN) == LOW) ? 1 : 0;
  if (now - last_edge_us >= DEBOUNCE_US && pressed != key_state) {
    last_edge_us = now;
    key_state = pressed;
    fixed = pushEdgeLocked(now, pressed);
  }
  portEXIT_CRITICAL(&key_mux);
  return fixed;
}

// Writes one key event line: "E,<seq>,<t_us>,<state>".
static void logEvent(const KeyEdge& e) {
  char line[48];
  int n = snprintf(line, sizeof(line), "E,%" PRIu32 ",%" PRId64 ",%u\n",
                   e.seq, e.t_us, (unsigned)e.state);
  Serial.write((const uint8_t*)line, n);
}

// Sends "H,<t_us>" every HEARTBEAT_MS (non-blocking); the time is read just before printing.
static void maybeSendHeartbeat() {
  static int64_t next_us = 0;
  int64_t now = esp_timer_get_time();
  if (now < next_us) return;
  char line[32];
  int n = snprintf(line, sizeof(line), "H,%" PRId64 "\n", now);
  Serial.write((const uint8_t*)line, n);
  next_us += (int64_t)HEARTBEAT_MS * 1000;
  if (next_us <= now) next_us = now + (int64_t)HEARTBEAT_MS * 1000;  // fell behind: skip, no burst
}

// Sends "# TIRESIAS keyer <version>" at boot and every BANNER_MS.
static void maybeSendBanner() {
  static int64_t next_us = 0;
  int64_t now = esp_timer_get_time();
  if (now < next_us) return;
  Serial.printf("# TIRESIAS keyer %s\n", FIRMWARE_VERSION);
  next_us = now + (int64_t)BANNER_MS * 1000;
}

// Reports ring-buffer overflows as a comment (the gap also shows in the seq numbers).
static void maybeReportDropped() {
  static uint32_t reported = 0;
  portENTER_CRITICAL(&key_mux);
  uint32_t dropped = dropped_edges;
  portEXIT_CRITICAL(&key_mux);
  if (dropped != reported) {
    Serial.printf("# dropped %" PRIu32 " edges (ring buffer full)\n", dropped - reported);
    reported = dropped;
  }
}

// Call once from setup(), after pinMode(BUTTON_PIN, INPUT_PULLUP).
static void setupKeyLogging() {
  maybeSendBanner();
  attachInterrupt(digitalPinToInterrupt(BUTTON_PIN), onButtonEdge, CHANGE);
}

// Call from loop(): logs buffered edges, calling onKeyChange(state) first for each one
// (so the tone switches with the lowest latency), then heartbeats and comments.
static void serviceKeyLogging(void (*onKeyChange)(uint8_t state)) {
  if (resyncKeyState()) Serial.print("# resync\n");
  KeyEdge e;
  while (popEdge(e)) {
    onKeyChange(e.state);
    logEvent(e);
  }
  maybeSendHeartbeat();
  maybeSendBanner();
  maybeReportDropped();
}
