"""Dataset loader for synthetic and real sessions.

Purpose: one loader for every model: lists sessions, reads audio/labels/metadata,
         and serves either duration sequences (M1) or spectrograms (M2).
         Which sessions go in train/test is decided by eval/splits.py.
Owner:   Youssef

Inputs:  data/synthetic/ or data/aligned/ + data/raw/ (files per docs/data_format.md;
         audio 8 kHz mono, labels element/t_start_ms/t_end_ms).
Outputs: SessionRecord objects; a torch Dataset yielding (features, target, lengths).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset


@dataclass
class SessionRecord:
    base: str              # {keyer_id}_{session_id}_{condition}
    keyer_id: str
    session_id: str
    condition: str
    text_keyed: str
    wav_path: Path
    key_log_path: Path
    labels_path: Path | None
    meta: dict


def list_sessions(root: Path) -> list[SessionRecord]:
    raise NotImplementedError


def load_audio(record: SessionRecord) -> np.ndarray:
    raise NotImplementedError


def load_labels(record: SessionRecord) -> pd.DataFrame:
    raise NotImplementedError


class MorseDataset(Dataset):
    """mode: 'durations' (M1) or 'spectrogram' (M2)."""

    def __init__(self, records: list[SessionRecord], mode: str = "durations") -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int):
        raise NotImplementedError


def collate_ctc(batch):
    """Pad a batch and return (inputs, targets, input_lengths, target_lengths)."""
    raise NotImplementedError
