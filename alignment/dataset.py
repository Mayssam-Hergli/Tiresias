"""Dataset loader for synthetic and real sessions.

Purpose: one loader for every model. Lists labelled sessions, cuts long
         recordings into training segments at word gaps (CTC cannot train on
         10-minute sequences), and serves either duration sequences (M1) or
         contract spectrograms (M2) with CTC targets. Which sessions go in
         train/test is decided by eval/splits.py.
Owner:   Youssef

Inputs:  a data root laid out as in docs/data_format.md (data/ or
         data/synthetic/): raw/{base}.wav and aligned/{base}.csv + .json.
Outputs: SessionRecord and Segment objects; MorseDataset items
         (features [T, F] float32 tensor, target [L] int64 tensor of CTC
         indices); collate_ctc batches for torch.nn.CTCLoss.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import Dataset

from common.formats import SessionPaths, parse_base, read_labels, read_meta, read_wav
from common.morse import MARKS, elements_to_text, text_to_indices

SAMPLE_RATE = 8_000
FRAME_LEN, FRAME_HOP, NFFT = 160, 40, 256          # contract framing (20 ms window, 5 ms hop)
FRAME_MS, FRAME_CENTRE_MS = 5.0, 10.0              # frame i is centred at 5 i + 10 ms
M2_BINS = slice(13, 39)                            # 406-1188 Hz, 26 bins (contract)
UNKNOWN = "*"
MODES = ("durations", "spectrogram")


@dataclass(frozen=True)
class SessionRecord:
    base: str                      # {keyer_id}_{session_id}_{condition}
    keyer_id: str
    session_id: str
    condition: str
    text_keyed: str
    wav_path: Path
    key_log_path: Path
    labels_path: Path | None       # None if the session is not aligned yet
    meta: dict[str, Any]           # aligned metadata when it exists (has "alignment"), else raw


def list_sessions(root: Path, labelled_only: bool = True) -> list[SessionRecord]:
    """Every session under root/raw/, sorted by name (aligned metadata preferred)."""
    records = []
    for wav in sorted((Path(root) / "raw").glob("*.wav")):
        paths = SessionPaths(Path(root), wav.stem)
        keyer_id, session_id, condition = parse_base(wav.stem)
        labelled = paths.labels.exists() and paths.aligned_meta.exists()
        if labelled_only and not labelled:
            continue
        meta = read_meta(paths.aligned_meta if labelled else paths.meta)
        records.append(SessionRecord(wav.stem, keyer_id, session_id, condition, meta["text_keyed"],
                                     paths.wav, paths.key_log, paths.labels if labelled else None, meta))
    return records


def load_audio(record: SessionRecord) -> np.ndarray:
    audio, _ = read_wav(record.wav_path)
    return audio


def load_labels(record: SessionRecord) -> pd.DataFrame:
    if record.labels_path is None:
        raise ValueError(f"{record.base} has no aligned labels; run python -m alignment.align first")
    return read_labels(record.labels_path)


# ---------------------------------------------------------------- segments

@dataclass(frozen=True)
class Segment:
    """A stretch of one session: audio window [start_ms, end_ms) and label rows [first, last]."""

    record: SessionRecord
    start_ms: float
    end_ms: float
    first_row: int
    last_row: int
    text: str            # CTC target: the text the labels spell, unknown letters removed
    n_unknown: int       # mark patterns that are not characters (left out of the target)


def segment_text(elements: list[str]) -> tuple[str, int]:
    """Target text of some label rows and the number of unknown letters dropped from it."""
    raw = elements_to_text(elements, unknown=UNKNOWN)
    return " ".join(raw.replace(UNKNOWN, "").split()), raw.count(UNKNOWN)


def make_segments(record: SessionRecord, labels: pd.DataFrame, duration_ms: float,
                  max_s: float = 20.0, pad_ms: float = 1000.0) -> list[Segment]:
    """Cut a session into segments of whole words, each keyed span at most max_s.

    Cuts are in the middle of word gaps; each segment keeps at most pad_ms of
    silence before its first and after its last mark. A single word longer
    than max_s becomes a segment of its own.
    """
    if len(labels) == 0:
        return []
    elements = labels["element"].tolist()
    starts = labels["t_start_ms"].to_numpy()
    ends = labels["t_end_ms"].to_numpy()
    word_gaps = [i for i, e in enumerate(elements) if e == "gap_word"]
    words = list(zip([0] + [g + 1 for g in word_gaps], [g - 1 for g in word_gaps] + [len(elements) - 1]))

    groups: list[tuple[int, int]] = []
    first, last = words[0]
    for w_first, w_last in words[1:]:
        if ends[w_last] - starts[first] <= max_s * 1000.0:
            last = w_last
        else:
            groups.append((first, last))
            first, last = w_first, w_last
    groups.append((first, last))

    segments = []
    for first, last in groups:
        before = (starts[first - 1] + ends[first - 1]) / 2 if first > 0 else 0.0
        after = (starts[last + 1] + ends[last + 1]) / 2 if last + 1 < len(elements) else duration_ms
        start_ms = max(before, starts[first] - pad_ms, 0.0)
        end_ms = min(after, ends[last] + pad_ms, duration_ms)
        text, n_unknown = segment_text(elements[first:last + 1])
        segments.append(Segment(record, float(start_ms), float(end_ms), first, last, text, n_unknown))
    return segments


# ---------------------------------------------------------------- features

def segment_durations(labels: pd.DataFrame, segment: Segment) -> np.ndarray:
    """[(is_on, duration_ms), ...] as float32 (n, 2): leading silence, elements, trailing silence."""
    rows = labels.iloc[segment.first_row:segment.last_row + 1]
    runs = [(0.0, rows["t_start_ms"].iloc[0] - segment.start_ms)]
    runs += [(1.0 if e in MARKS else 0.0, end - start)
             for e, start, end in zip(rows["element"], rows["t_start_ms"], rows["t_end_ms"])]
    runs.append((0.0, segment.end_ms - rows["t_end_ms"].iloc[-1]))
    return np.array([run for run in runs if run[1] > 0], dtype=np.float32)


def contract_spectrogram(audio: np.ndarray) -> np.ndarray:
    """Contract STFT (Hann 160, hop 40, FFT 256, 20 log10(|X| + 1e-6)), M2 bins only: (n_frames, 26).

    Must stay identical to dsp.frontend.stft()[13:39].T once that exists
    (tests/test_dataset.py checks it as soon as dsp implements stft).
    """
    if len(audio) < FRAME_LEN:
        return np.zeros((0, M2_BINS.stop - M2_BINS.start), dtype=np.float32)
    frames = sliding_window_view(audio.astype(np.float32), FRAME_LEN)[::FRAME_HOP]
    window = np.hanning(FRAME_LEN).astype(np.float32)
    out = np.empty((len(frames), M2_BINS.stop - M2_BINS.start), dtype=np.float32)
    for a in range(0, len(frames), 8192):
        spectrum = np.abs(np.fft.rfft(frames[a:a + 8192] * window, n=NFFT, axis=1))[:, M2_BINS]
        out[a:a + 8192] = 20.0 * np.log10(spectrum + 1e-6)
    return out


def frame_range(start_ms: float, end_ms: float, n_frames: int) -> slice:
    """Frames whose centre (5 i + 10 ms) lies in [start_ms, end_ms)."""
    first = max(int(np.ceil((start_ms - FRAME_CENTRE_MS) / FRAME_MS)), 0)
    last = min(int(np.ceil((end_ms - FRAME_CENTRE_MS) / FRAME_MS)), n_frames)
    return slice(first, max(first, last))


# ---------------------------------------------------------------- torch dataset

class MorseDataset(Dataset):
    """Segments of labelled sessions as (features [T, F], CTC target [L]).

    mode "durations" (M1): F = 2, (is_on, duration_ms) from the labels.
    mode "spectrogram" (M2): F = 26, contract log-magnitude bins 406-1188 Hz.
    `transform` (numpy features -> numpy features) is where models add their
    own normalization or augmentation. Spectrograms are computed once per
    session and kept in memory (cache_features=False recomputes each time).
    """

    def __init__(self, records: list[SessionRecord], mode: str = "durations", max_segment_s: float = 20.0,
                 transform: Callable[[np.ndarray], np.ndarray] | None = None,
                 cache_features: bool = True) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode, self.transform, self.cache_features = mode, transform, cache_features
        self._labels: dict[str, pd.DataFrame] = {}
        self._spectrograms: dict[str, np.ndarray] = {}
        self.segments: list[Segment] = []
        for record in records:
            labels = load_labels(record)
            self._labels[record.base] = labels
            duration_ms = float(record.meta.get("duration_s", 0.0)) * 1000.0 or self._audio_ms(record)
            self.segments += [s for s in make_segments(record, labels, duration_ms, max_segment_s) if s.text]

    @staticmethod
    def _audio_ms(record: SessionRecord) -> float:
        return len(load_audio(record)) / SAMPLE_RATE * 1000.0

    def __len__(self) -> int:
        return len(self.segments)

    def features(self, index: int) -> np.ndarray:
        segment = self.segments[index]
        if self.mode == "durations":
            return segment_durations(self._labels[segment.record.base], segment)
        spectrogram = self._spectrograms.get(segment.record.base)
        if spectrogram is None:
            spectrogram = contract_spectrogram(load_audio(segment.record))
            if self.cache_features:
                self._spectrograms[segment.record.base] = spectrogram
        return spectrogram[frame_range(segment.start_ms, segment.end_ms, len(spectrogram))]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(index)
        if self.transform is not None:
            features = self.transform(features)
        target = text_to_indices(self.segments[index].text)
        return (torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)),
                torch.tensor(target, dtype=torch.long))


def collate_ctc(batch: list[tuple[torch.Tensor, torch.Tensor]]
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad a batch for torch.nn.CTCLoss.

    Returns (inputs [B, T_max, F] zero-padded, targets [sum L] concatenated,
    input_lengths [B], target_lengths [B]).
    """
    features, targets = zip(*batch)
    inputs = torch.nn.utils.rnn.pad_sequence(list(features), batch_first=True)
    input_lengths = torch.tensor([len(f) for f in features], dtype=torch.long)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    return inputs, torch.cat(list(targets)), input_lengths, target_lengths
