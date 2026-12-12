"""Signal mixing + pitch augmentation for the masking track.

Moved from ``pipeline/mixing.py`` (Q12: quarantined side capability).
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import librosa
import numpy as np


def require_rng(rng: random.Random | None, what: str) -> random.Random:
    """Every stochastic step takes an explicit seed (CLAUDE.md): an unseeded
    ``random.Random()`` fallback made a masking set impossible to rebuild."""
    if rng is None:
        raise ValueError(f"{what} is random: pass rng=random.Random(<seed>)")
    return rng


def pitch_shift_random(
    wav: np.ndarray,
    sr: int,
    *,
    min_steps: int = -6,
    max_steps: int = 6,
    rng: random.Random,
) -> np.ndarray:
    steps = rng.randint(min_steps, max_steps)
    return librosa.effects.pitch_shift(wav, sr=sr, n_steps=steps)


def augment_with_pitch(
    chunks: Sequence[np.ndarray],
    sr: int,
    *,
    enabled: bool = True,
    rng: random.Random | None = None,
) -> list[np.ndarray]:
    """For each chunk, optionally add a pitch-shifted copy.

    WARNING: harmful for singing-synthesis training once F0 conditioning exists
    (detunes against the score); masking-track use only (docs/CODE_SURVEY.md).
    """
    if not enabled:
        return list(chunks)
    rng = require_rng(rng, "pitch augmentation")
    out: list[np.ndarray] = []
    for x in chunks:
        out.append(x)
        out.append(pitch_shift_random(x, sr, rng=rng))
    return out


def mix_average(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a + b) / 2.0


def mix_aligned_subset(
    a: Sequence[np.ndarray],
    b: Sequence[np.ndarray],
    percent: float,
    *,
    rng: random.Random,
) -> list[np.ndarray]:
    """Mix a random subset of index-aligned chunk pairs."""
    n = min(len(a), len(b))
    k = int(n * percent)
    if k <= 0:
        return []
    idxs = rng.sample(range(n), k)
    return [mix_average(a[i], b[i]) for i in idxs]


def mix_random_background(
    foreground: Sequence[np.ndarray],
    background: Sequence[np.ndarray],
    *,
    rng: random.Random,
) -> list[np.ndarray]:
    """Mix each foreground sample with a randomly chosen background sample."""
    if not background:
        raise ValueError("background is empty")
    out: list[np.ndarray] = []
    for fg in foreground:
        bg = background[rng.randint(0, len(background) - 1)]
        out.append(mix_average(fg, bg))
    return out


def mix_mel_npz_roundtrip(
    mel_npz_a: str,
    mel_npz_b: str,
    *,
    percent: float,
    rng: random.Random,
) -> list[np.ndarray]:
    """Legacy-parity only: mel -> Griffin-Lim audio -> mix. Very lossy; avoid for new work."""
    data_a = np.load(mel_npz_a)
    data_b = np.load(mel_npz_b)
    a = [data_a[k] for k in data_a.files]
    b = [data_b[k] for k in data_b.files]

    n = min(len(a), len(b))
    k = int(n * percent)
    if k <= 0:
        return []

    idxs = rng.sample(range(n), k)
    out: list[np.ndarray] = []
    for i in idxs:
        t1 = librosa.feature.inverse.mel_to_audio(a[i])
        t2 = librosa.feature.inverse.mel_to_audio(b[i])
        out.append(mix_average(t1, t2))
    return out
