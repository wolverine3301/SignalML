"""The model call, behind an interface (P8 plumbing, docs/PIPELINE_AND_CONTRACTS.md §S8).

Everything around the model — segmenting a score, addressing and caching renders, loading
the voice, assembling the vocal, mixing — lives in :mod:`signalml.synth.sing` and needs no
checkpoint. The one thing that does is "turn this phrase into audio", and that is the
:class:`SynthBackend` protocol: one segment in, one segment of mono audio (plus the
editable variance track, D12) out. The first real checkpoint is a second implementation of
this protocol registered in :data:`BACKENDS`; nothing else changes.

Two rules a backend must keep, because the render cache trusts them:

- **Determinism.** Output is a pure function of the :class:`SegmentRequest` and the
  backend's own identity. The cache key (``synth.render.RenderInputs``) hashes exactly the
  request fields plus :attr:`SynthBackend.backend_id` and the checkpoint; if a backend's
  audio depends on anything else, that input must be added to ``RenderInputs`` (and
  ``RENDER_KEY_VERSION`` bumped) or stale audio is served with no error.
- **Rate.** Audio comes back mono float32 at ``request.profile.sample_rate`` (Q11).

:class:`StubBackend` is a deterministic, seeded stand-in: it does not sing. It renders each
note as a short harmonic tone at the note's pitch so the plumbing — cache, assembly, mix —
can be exercised and listened to end to end. **Its output must never be mistaken for a
voice**; ``sing`` warns whenever it is used.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from .render import VarianceTrack

if TYPE_CHECKING:
    from ..config import AudioProfile
    from ..score.segment import Segment


@dataclass(frozen=True)
class SegmentRequest:
    """Everything a backend may use to render one phrase. Mirrors ``RenderInputs``."""

    segment: Segment
    voice: str
    embedding: np.ndarray  # the voice: one d-dim vector
    profile: AudioProfile  # sample rate / hop come from here, never from literals
    seed: int


@dataclass(frozen=True)
class SegmentResult:
    audio: np.ndarray  # mono float32, ``profile.sample_rate``, one phrase long
    variance: VarianceTrack  # what drove the audio — persisted beside it


@runtime_checkable
class SynthBackend(Protocol):
    """Segment in, audio out. See the module docstring for what the cache requires."""

    # Names the implementation (and its version) in the cache key, so audio from one
    # backend can never answer a request made of another.
    backend_id: str
    # Hash of the loaded checkpoint, or None if the backend has none to disagree with a
    # voice's pin (the stub). A real backend returns its checkpoint hash and ``sing``
    # refuses voices pinned to a different one.
    checkpoint_sha256: str | None
    # True when the audio is a placeholder; ``sing`` warns and stamps the render record.
    is_stub: bool

    def render_segment(self, request: SegmentRequest) -> SegmentResult: ...


class StubBackend:
    """Deterministic placeholder renderer — seeded, offline, CPU-only, not a singer."""

    backend_id = "stub/1"
    checkpoint_sha256 = None
    is_stub = True

    # Bump with ``backend_id`` when the synthesis below changes: the id is in the cache
    # key, so old stub renders miss instead of answering for the new sound.
    _PARTIALS = 6
    _FADE_SEC = 0.01
    _PEAK = 0.3

    def render_segment(self, request: SegmentRequest) -> SegmentResult:
        sr = request.profile.sample_rate
        hop = request.profile.hop_length
        seg = request.segment
        n_samples = int(round(seg.duration * sr))
        rng = np.random.default_rng(_derive_seed(request))

        # Timbre: partial amplitudes from the voice embedding, so two voices sing the
        # same phrase differently. A seeded jitter makes the seed audible too.
        weights = _partial_weights(request.embedding, self._PARTIALS)
        phase = rng.uniform(0.0, 2 * np.pi, size=self._PARTIALS)

        audio = np.zeros(n_samples, dtype=np.float64)
        phonemes: list[str] = []
        durations: list[float] = []
        for note in seg.notes:
            t0 = int(round((note.start - seg.start) * sr))
            t1 = min(int(round((note.end - seg.start) * sr)), n_samples)
            if t1 <= t0:
                continue
            hz = 440.0 * 2.0 ** ((note.midi - 69) / 12.0)
            t = np.arange(t1 - t0) / sr
            tone = np.zeros_like(t)
            for k in range(self._PARTIALS):
                if hz * (k + 1) < sr / 2:  # no aliasing at the dev rate
                    tone += weights[k] * np.sin(2 * np.pi * hz * (k + 1) * t + phase[k])
            fade = min(int(self._FADE_SEC * sr), (t1 - t0) // 2)
            if fade > 0:
                ramp = np.linspace(0.0, 1.0, fade, endpoint=False)
                tone[:fade] *= ramp
                tone[-fade:] *= ramp[::-1]
            audio[t0:t1] += tone

            # Variance: a note's duration split evenly across its phonemes. Slur
            # continuations carry none, so they lengthen the held vowel's note instead.
            if note.phonemes:
                share = (note.end - note.start) / len(note.phonemes)
                phonemes.extend(note.phonemes)
                durations.extend([share] * len(note.phonemes))
            elif durations:
                durations[-1] += note.end - note.start

        peak = float(np.max(np.abs(audio))) if n_samples else 0.0
        if peak > 0:
            audio *= self._PEAK / peak

        variance = _stub_variance(request, hop, phonemes, durations)
        return SegmentResult(audio=audio.astype(np.float32), variance=variance)


def _derive_seed(request: SegmentRequest) -> int:
    """Seed from (song seed, phrase content, voice) — not from position in the song, so
    a phrase moved later in the score renders to the same audio, matching its cache key."""
    h = hashlib.sha256()
    h.update(str(request.seed).encode())
    h.update(request.segment.content_hash.encode())
    h.update(np.ascontiguousarray(request.embedding, dtype=np.float32).tobytes())
    return int.from_bytes(h.digest()[:8], "big")


def _partial_weights(embedding: np.ndarray, n: int) -> np.ndarray:
    """Positive, 1/k-tilted amplitudes for ``n`` partials, shaped by the embedding."""
    vec = np.asarray(embedding, dtype=np.float64).ravel()
    if vec.size == 0:
        vec = np.zeros(1)
    # Fold the vector into n buckets so any embedding dimension works.
    folded = np.array([vec[i::n].sum() if vec[i::n].size else 0.0 for i in range(n)])
    scale = float(np.max(np.abs(folded))) or 1.0
    tilt = 1.0 / np.arange(1, n + 1)
    return tilt * (1.0 + 0.5 * np.tanh(folded / scale))


def _stub_variance(
    request: SegmentRequest, hop: int, phonemes: list[str], durations: list[float]
) -> VarianceTrack:
    seg = request.segment
    sr = request.profile.sample_rate
    n_frames = max(int(np.ceil(seg.duration * sr / hop)), 1)
    f0 = np.zeros(n_frames)
    voiced = np.zeros(n_frames, dtype=bool)
    for note in seg.notes:
        a = int(round((note.start - seg.start) * sr / hop))
        b = min(int(round((note.end - seg.start) * sr / hop)), n_frames)
        f0[a:b] = 440.0 * 2.0 ** ((note.midi - 69) / 12.0)
        voiced[a:b] = True
    return VarianceTrack(
        origin="predicted",
        sample_rate=sr,
        frame_hop=hop,
        phonemes=phonemes,
        durations_sec=durations,
        f0_hz=[round(float(x), 4) for x in f0],
        voiced=[bool(v) for v in voiced],
        notes="stub backend: flat per-note pitch, even phoneme split — not a prediction",
    )


# name -> factory. A real checkpoint backend registers here (P8 proper); the CLI's
# ``--backend`` choices come from this table.
BACKENDS: dict[str, type] = {"stub": StubBackend}


def make_backend(name: str) -> SynthBackend:
    try:
        return BACKENDS[name]()
    except KeyError:
        raise KeyError(f"unknown synth backend {name!r}; available: {sorted(BACKENDS)}") from None
