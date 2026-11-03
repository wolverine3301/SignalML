"""Mixdown: a vocal and an optional backing track -> one mono WAV's worth of audio.

Model-free DSP, applied *after* the render cache — a mix is cheap, so changing the
balance never costs a re-render and ``mix`` parameters are deliberately **not** part of
``RenderInputs``.

Conventions follow S4 clean (``stages/clean.py``): loudness is integrated LUFS from
pyloudnorm, gain is applied linearly, and a sample-peak ceiling is the last word. Unlike
clean, a mix has two sources, so the policy is relative:

1. Each stem is brought to its own target — the vocal to ``vocal_lufs``, the backing to
   ``vocal_lufs - backing_offset_db`` — so the balance is the same whatever level the
   backing file happened to be exported at.
2. The stems are summed, padded to a common length.
3. If the sum's peak exceeds the ceiling the *whole mix* is scaled down. Balance is
   preserved; only overall level gives way.

A stem too short or too quiet to measure (pyloudnorm needs a 400 ms gating block, and
silence has no loudness) is left at unity gain and reported in the stats, as clean does
for silent input.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pyloudnorm as pyln

# Streaming-ish default: loud enough to audition, with headroom for the backing offset.
DEFAULT_VOCAL_LUFS = -18.0
DEFAULT_BACKING_OFFSET_DB = 6.0  # backing sits this far below the vocal
DEFAULT_PEAK_CEILING_DBFS = -1.0  # same ceiling S4 clean uses

LengthPolicy = Literal["longest", "vocal", "backing"]


@dataclass(frozen=True)
class MixConfig:
    vocal_lufs: float = DEFAULT_VOCAL_LUFS
    backing_offset_db: float = DEFAULT_BACKING_OFFSET_DB
    peak_ceiling_dbfs: float = DEFAULT_PEAK_CEILING_DBFS
    # "longest": nothing is cut (default — a vocal that ends before the backing leaves the
    # backing's tail intact, and vice versa). "vocal"/"backing": fit the mix to one of
    # them, trimming the other if it runs over and padding with silence if it falls short.
    length: LengthPolicy = "longest"


@dataclass
class MixStats:
    """What the mix did — for the CLI summary and the render log."""

    sample_rate: int
    length_samples: int
    vocal_samples: int
    backing_samples: int | None
    vocal_lufs_before: float | None = None
    backing_lufs_before: float | None = None
    vocal_gain_db: float = 0.0
    backing_gain_db: float = 0.0
    mix_gain_db: float = 0.0  # <= 0: the ceiling can only turn the mix down
    peak_clamped: bool = False
    mix_lufs: float | None = None
    mix_peak_dbfs: float | None = None
    notes: list[str] = field(default_factory=list)


def measure_lufs(y: np.ndarray, sr: int) -> float | None:
    """Integrated loudness, or None when it cannot be measured (silent or < 400 ms)."""
    if y.size == 0:
        return None
    try:
        lufs = float(pyln.Meter(sr).integrated_loudness(y.astype(np.float64)))
    except ValueError:  # pyloudnorm: audio shorter than the 400 ms gating block
        return None
    return lufs if np.isfinite(lufs) else None


def _to_target(
    y: np.ndarray, sr: int, target_lufs: float
) -> tuple[np.ndarray, float | None, float]:
    """``(audio at target, loudness before, gain dB applied)``; unity when unmeasurable."""
    before = measure_lufs(y, sr)
    if before is None:
        return y, None, 0.0
    gain_db = target_lufs - before
    return (y * 10 ** (gain_db / 20)).astype(np.float32), before, gain_db


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    if len(y) >= n:
        return y[:n]
    return np.concatenate([y, np.zeros(n - len(y), dtype=y.dtype)])


def mixdown(
    vocal: np.ndarray,
    sr: int,
    backing: np.ndarray | None = None,
    config: MixConfig | None = None,
) -> tuple[np.ndarray, MixStats]:
    """Mix ``vocal`` (mono, ``sr``) with an optional mono ``backing`` at the same rate.

    Both inputs must already be at ``sr`` — load the backing with ``audio.load_audio`` and
    the active profile's ``AudioConfig`` to get resampling and mono fold-down. Returns
    float32 mono audio and the stats of what was done to it.
    """
    cfg = config or MixConfig()
    if cfg.length not in ("longest", "vocal", "backing"):
        raise ValueError(f"unknown length policy {cfg.length!r}")
    if cfg.length == "backing" and backing is None:
        raise ValueError("length policy 'backing' needs a backing track")
    for name, y in (("vocal", vocal), ("backing", backing)):
        if y is not None and y.ndim != 1:
            raise ValueError(f"{name} must be mono (1-D), got shape {y.shape}")

    stats = MixStats(
        sample_rate=sr,
        length_samples=0,
        vocal_samples=len(vocal),
        backing_samples=None if backing is None else len(backing),
    )

    v, stats.vocal_lufs_before, stats.vocal_gain_db = _to_target(vocal, sr, cfg.vocal_lufs)
    if stats.vocal_lufs_before is None:
        stats.notes.append("vocal too short or silent to measure, left at unity gain")

    if backing is None:
        n = len(v)
        mix = v.astype(np.float32)
    else:
        b, stats.backing_lufs_before, stats.backing_gain_db = _to_target(
            backing, sr, cfg.vocal_lufs - cfg.backing_offset_db
        )
        if stats.backing_lufs_before is None:
            stats.notes.append("backing too short or silent to measure, left at unity gain")
        if len(v) != len(b):
            stats.notes.append(
                f"length mismatch: vocal {len(v) / sr:.2f}s vs backing {len(b) / sr:.2f}s, "
                f"mixed to the {cfg.length} one"
            )
        n = {"longest": max(len(v), len(b)), "vocal": len(v), "backing": len(b)}[cfg.length]
        mix = (_fit(v, n) + _fit(b, n)).astype(np.float32)

    ceiling = 10 ** (cfg.peak_ceiling_dbfs / 20)
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > ceiling:
        mix = (mix * (ceiling / peak)).astype(np.float32)
        stats.peak_clamped = True
        stats.mix_gain_db = 20 * float(np.log10(ceiling / peak))
        peak = ceiling

    stats.length_samples = n
    stats.mix_lufs = measure_lufs(mix, sr)
    stats.mix_peak_dbfs = 20 * float(np.log10(peak)) if peak > 0 else None
    return mix, stats
