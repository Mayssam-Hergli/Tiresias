"""Live dashboard (pyqtgraph).

Purpose: show the spectrogram, envelope, decoded text and operator name live.
Owner:   Mayssam

Inputs:  LiveState updates from live/stream.py (polled by a Qt timer).
Outputs: a window with 4 panels: scrolling spectrogram, envelope with threshold,
         decoded text, operator name / confidence.
"""
from __future__ import annotations

import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets


class Dashboard(QtWidgets.QMainWindow):
    def __init__(self, pipeline) -> None:
        super().__init__()
        # TODO: layout + widgets (pg.ImageItem, pg.PlotWidget, QLabel...)
        raise NotImplementedError

    def refresh(self) -> None:
        """Called by a QTimer: pull pipeline.step() and update the panels."""
        raise NotImplementedError


def main() -> None:
    """CLI: python -m live.dashboard --decoder b1"""
    # TODO: argparse, QApplication, timer
    raise NotImplementedError


if __name__ == "__main__":
    main()
