"""Real-time pipeline.

Purpose: stream the mic through the DSP front end, run the selected decoder via
         the shared decode() interface (decoders/base.py) and operator ID, and
         publish results to the dashboard. Any of b0/b1/m1/m2 plugs in the same
         way: audio decoders get raw chunks, duration decoders get new durations.
         The audio callback only queues blocks; all work happens in step().
Owner:   Mayssam (built by Youssef)

Inputs:  live microphone audio (sounddevice, 8 kHz mono, 20 ms blocks) or a WAV
         file played at real speed (--wav, no microphone needed); decoder name
         (b0 / b1 / m1 / m2) and its init_state() config; optional operator ID.
Outputs: LiveState updates: new spectrogram columns, new envelope frames, newly
         decoded text, operator ID (or "unknown").

CLI (from the repo root):
  python -m live.stream --decoder b1                  # microphone, Ctrl+C to stop
  python -m live.stream --decoder b1 --wav file.wav   # a recording, played at real speed
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from common.formats import read_wav
from decoders.base import get_decoder
from dsp.frontend import FrontendConfig, StreamingFrontend

SAMPLE_RATE = 8_000
BLOCK_SIZE = 160  # 20 ms
IDENTIFY_EVERY_S = 5.0
IDENTIFY_DURATIONS = 200  # most recent on/off runs given to operator ID

Identify = Callable[[list[tuple[bool, float]]], tuple[str, float]]


@dataclass
class LiveState:
    spectrogram_col: np.ndarray | None = None   # new STFT columns (129, k), dB
    envelope: np.ndarray | None = None          # new normalized envelope frames
    text: str = ""                              # text decoded in this step
    operator: str = "unknown"
    extra: dict = field(default_factory=dict)   # tone_hz, wpm, confidence, ...


class LivePipeline:
    def __init__(self, decoder: str = "b1", device: int | str | None = None,
                 decoder_config: dict[str, Any] | None = None, frontend_config: FrontendConfig | None = None,
                 identify: Identify | None = None) -> None:
        """decoder: name in decoders.base.REGISTRY; identify: operator ID function (optional)."""
        self.decoder_name = decoder
        self.decoder = get_decoder(decoder)
        self.decoder_state = self.decoder.init_state(**(decoder_config or {}))
        self.frontend = StreamingFrontend(frontend_config)
        self.device, self.identify = device, identify
        self.text = ""
        self.operator, self.confidence = "unknown", 0.0
        self._recent: deque[tuple[bool, float]] = deque(maxlen=IDENTIFY_DURATIONS)
        self._since_identify = 0.0
        self._queue: queue.Queue[np.ndarray] = queue.Queue()
        self._stream: Any = None
        self._player: threading.Thread | None = None
        self._stop = threading.Event()

    # ---------------------------------------------------------------- audio in

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        """sounddevice callback: copy the block into a queue, nothing heavy here."""
        self._queue.put(indata[:, 0].astype(np.float32).copy())

    def feed(self, audio: np.ndarray) -> None:
        """Queue audio directly (tests, file playback)."""
        self._queue.put(np.asarray(audio, dtype=np.float32))

    def start(self) -> None:
        """Open the microphone at 8 kHz (MME/DirectSound convert; WASAPI with auto_convert)."""
        import sounddevice as sd

        extra = None
        info = sd.query_devices(self.device, kind="input")
        if "WASAPI" in sd.query_hostapis(info["hostapi"])["name"]:
            extra = sd.WasapiSettings(auto_convert=True)
        self._stream = sd.InputStream(device=self.device, channels=1, samplerate=SAMPLE_RATE, dtype="float32",
                                      blocksize=BLOCK_SIZE, callback=self._audio_callback, extra_settings=extra)
        self._stream.start()

    def play_file(self, path: Path, speed: float = 1.0) -> None:
        """Feed a WAV in 20 ms blocks at real speed (x speed) from a background thread."""
        audio, _ = read_wav(path)

        def run() -> None:
            started = time.perf_counter()
            for i in range(0, len(audio), BLOCK_SIZE):
                due = started + i / SAMPLE_RATE / speed
                if self._stop.wait(max(0.0, due - time.perf_counter())):
                    return
                self.feed(audio[i:i + BLOCK_SIZE])

        self._player = threading.Thread(target=run, daemon=True)
        self._player.start()

    def stop(self) -> None:
        self._stop.set()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._player is not None:
            self._player.join(timeout=2.0)

    @property
    def playing(self) -> bool:
        return self._player is not None and self._player.is_alive()

    # ---------------------------------------------------------------- processing

    def _decode(self, chunk: np.ndarray, durations: list[tuple[bool, float]]) -> str:
        if self.decoder.INPUT_KIND == "audio":
            text, self.decoder_state = self.decoder.decode(chunk, self.decoder_state)
        elif durations:
            text, self.decoder_state = self.decoder.decode(durations, self.decoder_state)
        else:
            text = ""
        return text

    def _maybe_identify(self, seconds: float) -> None:
        self._since_identify += seconds
        if self.identify is None or self._since_identify < IDENTIFY_EVERY_S:
            return
        self._since_identify = 0.0
        if sum(on for on, _ in self._recent) >= 20:  # enough marks to say something
            self.operator, self.confidence = self.identify(list(self._recent))

    def process(self, chunk: np.ndarray) -> LiveState:
        """Run one chunk through front end, decoder and operator ID."""
        out = self.frontend.process(chunk)
        self._recent.extend(out.durations)
        text = self._decode(chunk, out.durations)
        self.text += text
        self._maybe_identify(len(chunk) / SAMPLE_RATE)
        wpm = getattr(self.decoder_state, "wpm", None)
        extra = {"tone_hz": out.tone_hz, "confidence": self.confidence, "durations": out.durations}
        if wpm is not None:
            extra["wpm"] = float(wpm)
        return LiveState(out.spectrogram, out.envelope, text, self.operator, extra)

    def step(self) -> LiveState:
        """Process every queued block (non-blocking); one LiveState for all of them."""
        blocks = []
        while True:
            try:
                blocks.append(self._queue.get_nowait())
            except queue.Empty:
                break
        if not blocks:
            return LiveState(np.zeros((129, 0)), np.zeros(0), "", self.operator,
                             {"tone_hz": self.frontend.tone_hz, "confidence": self.confidence, "durations": []})
        return self.process(np.concatenate(blocks))


def decode_audio(audio: np.ndarray, decoder: str = "b1", block: int = BLOCK_SIZE, **decoder_config: Any) -> str:
    """Offline helper: run a whole recording through the live pipeline block by block."""
    pipeline = LivePipeline(decoder, decoder_config=decoder_config)
    for i in range(0, len(audio), block):
        pipeline.process(audio[i:i + block])
    pipeline.process(np.zeros(SAMPLE_RATE * 3, dtype=np.float32))  # trailing silence ends the last word
    return pipeline.text.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m live.stream", description="Live Morse decoding in the terminal.")
    parser.add_argument("--decoder", default="b1", help="b0, b1, m1 or m2")
    parser.add_argument("--device", type=lambda v: int(v) if v.isdigit() else v, help="input device (see recorder --list-devices)")
    parser.add_argument("--wav", type=Path, help="decode this recording at real speed instead of the microphone")
    parser.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = until Ctrl+C / end of file)")
    parser.add_argument("--operator-model", type=Path, help="operator ID model (python -m operator_id.train)")
    args = parser.parse_args(argv)
    identify = None
    if args.operator_model:
        import operator_id
        operator_model = operator_id.load_model(args.operator_model)
        identify = lambda durations: operator_id.identify(durations, operator_model)  # noqa: E731
    pipeline = LivePipeline(args.decoder, device=args.device, identify=identify)
    if args.wav:
        pipeline.play_file(args.wav)
    else:
        pipeline.start()
    print(f"Decoding with {args.decoder} ({'file ' + str(args.wav) if args.wav else 'microphone'}), Ctrl+C to stop", flush=True)
    started, operator_shown = time.perf_counter(), "unknown"
    try:
        while True:
            state = pipeline.step()
            if state.text:
                print(state.text, end="", flush=True)
            if identify is not None and state.operator != operator_shown:
                operator_shown = state.operator
                print(f" [operator: {operator_shown} {pipeline.confidence:.0%}] ", end="", flush=True)
            if args.seconds and time.perf_counter() - started > args.seconds:
                break
            if args.wav and not pipeline.playing and pipeline._queue.empty():
                state = pipeline.process(np.zeros(3 * SAMPLE_RATE, dtype=np.float32))
                print(state.text, flush=True)
                break
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
