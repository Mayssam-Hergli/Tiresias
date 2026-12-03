"""Live dashboard (matplotlib).

Purpose: show the spectrogram, envelope, decoded text and operator name live.
         Built with matplotlib (TkAgg window) instead of pyqtgraph: pyqtgraph
         needs a Qt binding (PySide6 / PyQt) that is not in requirements.txt,
         while matplotlib already is. All processing stays in live/stream.py;
         this module only draws.
Owner:   Mayssam (built by Youssef)

Inputs:  LiveState updates from live/stream.py, polled every 50 ms by a
         matplotlib timer.
Outputs: a window with 4 panels: scrolling spectrogram (last 6 s, 0-2 kHz),
         normalized envelope with the on/off thresholds, decoded text, and a
         status line (decoder, tone, WPM, operator + confidence). --save-png
         renders a snapshot headless instead (report figures, tests).

CLI (from the repo root):
  python -m live.dashboard --decoder b1 [--operator-model checkpoints/operator_id.pkl]
  python -m live.dashboard --decoder b1 --wav file.wav
  python -m live.dashboard --decoder b1 --wav file.wav --save-png report/figures/dashboard.png
"""
from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import numpy as np

from live.stream import SAMPLE_RATE, LivePipeline, LiveState

FRAME_RATE = 200.0          # contract: 5 ms hop
MAX_BIN = 65                # 0-2000 Hz of the 129 STFT bins (31.25 Hz each)
THRESHOLD_ON, THRESHOLD_OFF = 0.55, 0.45
INK, INK_2, GRID, AXIS, LINE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
RAMP = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]


class Dashboard:
    def __init__(self, pipeline: LivePipeline, history_s: float = 6.0, text_chars: int = 240) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap

        self.pipeline = pipeline
        self.n = int(history_s * FRAME_RATE)
        self.text_chars = text_chars
        self.spec = np.full((MAX_BIN, self.n), -120.0)
        self.env = np.zeros(self.n)
        self.state = LiveState()
        self.fig = plt.figure(figsize=(11, 7.5), facecolor="#ffffff")
        grid = self.fig.add_gridspec(4, 1, height_ratios=[3, 1.4, 1.3, 0.3], hspace=0.35)
        self.ax_spec, self.ax_env, self.ax_text = (self.fig.add_subplot(grid[i]) for i in range(3))
        t = np.arange(-self.n, 0) / FRAME_RATE
        cmap = LinearSegmentedColormap.from_list("tiresias_blue", RAMP)
        self.image = self.ax_spec.imshow(self.spec, origin="lower", aspect="auto", cmap=cmap, vmin=-90, vmax=-20,
                                         extent=(t[0], 0, 0, MAX_BIN * SAMPLE_RATE / 256))
        self.ax_spec.set_ylabel("Frequency (Hz)")
        (self.line,) = self.ax_env.plot(t, self.env, color=LINE, linewidth=1.2)
        for level, name in ((THRESHOLD_ON, "on"), (THRESHOLD_OFF, "off")):
            self.ax_env.axhline(level, color=AXIS, linewidth=0.8)
            self.ax_env.text(0.002, level, f" {name}", transform=self.ax_env.get_yaxis_transform(),
                             va="center", fontsize=8, color=INK_2)
        self.ax_env.set_ylim(-0.1, 1.4)
        self.ax_env.set_xlim(t[0], 0)
        self.ax_env.set_ylabel("Envelope")
        self.ax_env.set_xlabel("Time (s)")
        self.ax_text.axis("off")
        self.text = self.ax_text.text(0.0, 1.0, "", va="top", ha="left", fontsize=13, color=INK,
                                      family="monospace", transform=self.ax_text.transAxes)
        self.status = self.fig.text(0.07, 0.035, "", fontsize=10, color=INK_2)
        self.title = self.fig.suptitle("TIRESIAS  live Morse decoder", x=0.07, ha="left", fontsize=13, color=INK)
        for ax in (self.ax_spec, self.ax_env):
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(colors=INK_2, labelsize=8)
            ax.yaxis.label.set_color(INK_2)
            ax.xaxis.label.set_color(INK_2)
        self.ax_env.grid(axis="y", color=GRID, linewidth=0.6)

    def update(self, state: LiveState) -> None:
        """Scroll the new frames in and refresh the text and status."""
        if state.spectrogram_col is not None and state.spectrogram_col.shape[1]:
            cols = state.spectrogram_col[:MAX_BIN, -self.n:]
            self.spec = np.concatenate([self.spec[:, cols.shape[1]:], cols], axis=1)
        if state.envelope is not None and len(state.envelope):
            new = np.asarray(state.envelope)[-self.n:]
            self.env = np.concatenate([self.env[len(new):], new])
        self.state = state

    def draw(self) -> None:
        self.image.set_data(self.spec)
        self.line.set_ydata(np.clip(self.env, -0.1, 1.4))
        shown = self.pipeline.text[-self.text_chars:]
        self.text.set_text("\n".join(textwrap.wrap(shown, 60)) or "(listening...)")
        extra = self.state.extra
        wpm = f"{extra['wpm']:.0f} WPM" if "wpm" in extra else "-"
        operator = self.pipeline.operator
        who = f"{operator} ({self.pipeline.confidence:.0%})" if operator != "unknown" else "unknown"
        self.status.set_text(f"decoder {self.pipeline.decoder_name}   tone {extra.get('tone_hz', 0):.0f} Hz"
                             f"   speed {wpm}   operator {who}")

    def refresh(self, _frame: int | None = None) -> tuple:
        """Called by the timer: pull pipeline.step() and update the panels."""
        self.update(self.pipeline.step())
        self.draw()
        return self.image, self.line, self.text, self.status

    def run(self) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation

        self._animation = FuncAnimation(self.fig, self.refresh, interval=50, cache_frame_data=False, blit=False)
        plt.show()

    def snapshot(self, path: Path) -> None:
        self.draw()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(path, dpi=120)


def render_file(pipeline: LivePipeline, wav: Path, out: Path, seconds: float | None = None) -> Dashboard:
    """Headless: run a recording through the pipeline as fast as possible and save the last view."""
    import matplotlib

    matplotlib.use("Agg")
    from common.formats import read_wav

    audio, _ = read_wav(wav)
    if seconds:
        audio = audio[: int(seconds * SAMPLE_RATE)]
    board = Dashboard(pipeline)
    for i in range(0, len(audio), 1600):  # 200 ms blocks
        board.update(pipeline.process(audio[i:i + 1600]))
    board.update(pipeline.process(np.zeros(SAMPLE_RATE // 2, dtype=np.float32)))
    board.snapshot(out)
    return board


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m live.dashboard", description="TIRESIAS live dashboard.")
    parser.add_argument("--decoder", default="b1", help="b0, b1, m1 or m2")
    parser.add_argument("--device", type=lambda v: int(v) if v.isdigit() else v)
    parser.add_argument("--wav", type=Path, help="play this recording instead of the microphone")
    parser.add_argument("--operator-model", type=Path, help="operator ID model (python -m operator_id.train)")
    parser.add_argument("--save-png", type=Path, help="with --wav: render headless and save a snapshot")
    parser.add_argument("--seconds", type=float, help="with --save-png: only the first N seconds")
    args = parser.parse_args(argv)
    identify = None
    if args.operator_model:
        import operator_id
        operator_model = operator_id.load_model(args.operator_model)
        identify = lambda durations: operator_id.identify(durations, operator_model)  # noqa: E731
    pipeline = LivePipeline(args.decoder, device=args.device, identify=identify)
    if args.save_png:
        if not args.wav:
            parser.error("--save-png needs --wav")
        render_file(pipeline, args.wav, args.save_png, args.seconds)
        print(f"saved {args.save_png}: {pipeline.text.strip()}")
        return 0
    import matplotlib

    matplotlib.use("TkAgg")
    board = Dashboard(pipeline)
    if args.wav:
        pipeline.play_file(args.wav)
    else:
        pipeline.start()
    try:
        board.run()
    finally:
        pipeline.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
