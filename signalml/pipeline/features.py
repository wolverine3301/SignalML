# -*- coding: utf-8 -*-
"""Mel/STFT feature extraction from chunk lists (merges into stages/features.py in P4)."""
from __future__ import annotations

from collections.abc import Sequence

import librosa
import numpy as np

from ..config import SpectrogramConfig


def mels_from_chunks(chunks: Sequence[np.ndarray], cfg: SpectrogramConfig, *,
                     sr: int) -> list[np.ndarray]:
    """Mel spectrograms of audio at ``sr`` (the active profile's rate). Without it
    librosa builds its filterbank for 22.05 kHz - the hardcoded-rate bug class - and at
    44.1 kHz every band sits an octave off."""
    return [
        librosa.feature.melspectrogram(
            y=x,
            sr=sr,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            n_mels=cfg.n_mels,
            fmax=cfg.fmax,
        )
        for x in chunks
    ]


def stft_from_chunks(chunks: Sequence[np.ndarray], cfg: SpectrogramConfig) -> list[np.ndarray]:
    return [
        librosa.stft(
            x,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
        )
        for x in chunks
    ]
