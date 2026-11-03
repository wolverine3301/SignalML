"""S8 ``signalml sing``: score + voice (+ backing track) -> one mixed mono WAV.

The orchestration around the model call, with the call itself behind
:class:`~signalml.synth.backend.SynthBackend`:

1. split the score into phrase segments (``score.segment``);
2. for each, build its :class:`~signalml.synth.render.RenderInputs`, reuse the cached
   render if there is one, otherwise ask the backend and cache the result (audio +
   variance track + record, D12);
3. place the segment audio at its position in a vocal buffer;
4. mix with the backing track, if any (``synth.mixdown``), and write the WAV.

Everything that changes a segment's audio is in ``RenderInputs``; the mix is applied
after the cache and is not, by design (re-balancing a mix must not cost a re-render).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from ..audio import load_audio
from ..config import AudioProfile, active_profile
from ..manifest import resolve_data_root, sha256_file
from ..score import DEFAULT_MIN_REST_SEC, Segment, load_score, split_segments
from .backend import SegmentRequest, SynthBackend
from .mixdown import MixConfig, MixStats, mixdown
from .render import (
    RenderInputs,
    artifact_path,
    find_cached,
    new_record,
    render_dir,
    save_record,
    save_variance,
)

VOICES_DIRNAME = "voices"
PROFILE_FILENAME = "profile.json"
EMBEDDING_FILENAME = "embedding.npy"
OUT_DIRNAME = "out"
AUDIO_ARTIFACT = "audio.wav"
VARIANCE_ARTIFACT = "variance.json"


class SingError(RuntimeError):
    """A problem the user can fix (bad voice, mismatched checkpoint, invalid score)."""


@dataclass(frozen=True)
class VoiceProfile:
    """The parts of ``voices/<name>/`` a render needs. Read-only view of the contract (§6)."""

    name: str
    directory: Path
    embedding: np.ndarray
    embedding_sha256: str
    checkpoint: str | None  # the checkpoint hash the voice is pinned to


def load_voice(ref: str | Path, data_root: str | Path) -> VoiceProfile:
    """Resolve ``ref`` to a voice: a directory containing ``profile.json``, or a name in
    ``DATA_ROOT/voices``. The embedding hash is the file's bytes hash — the same value the
    Studio API reports, so the two derive identical cache keys for a voice."""
    candidate = Path(ref)
    banked = Path(data_root) / VOICES_DIRNAME / str(ref)
    if (candidate / PROFILE_FILENAME).is_file():
        directory = candidate
    elif (banked / PROFILE_FILENAME).is_file():
        directory = banked
    else:
        raise SingError(
            f"voice {str(ref)!r} not found: no {PROFILE_FILENAME} in {candidate} or {banked}"
        )

    try:
        profile = json.loads((directory / PROFILE_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SingError(f"unreadable voice profile {directory / PROFILE_FILENAME}: {exc}") from exc
    if not isinstance(profile, dict):
        raise SingError(f"{directory / PROFILE_FILENAME} is not a JSON object")

    emb_path = directory / EMBEDDING_FILENAME
    if not emb_path.is_file():
        raise SingError(f"voice {directory.name!r} has no {EMBEDDING_FILENAME}")
    return VoiceProfile(
        name=str(profile.get("name") or directory.name),
        directory=directory,
        embedding=np.load(emb_path).astype(np.float32),
        embedding_sha256=sha256_file(emb_path),
        checkpoint=profile.get("checkpoint"),
    )


@dataclass
class SegmentOutcome:
    index: int
    cache_key: str
    cached: bool
    audio_sec: float
    elapsed_sec: float  # 0.0 for a cache hit


@dataclass
class SingResult:
    out_path: Path
    sample_rate: int
    audio_profile: str
    seed: int
    backend_id: str
    is_stub: bool
    mix: MixStats
    segments: list[SegmentOutcome] = field(default_factory=list)

    @property
    def n_cached(self) -> int:
        return sum(1 for s in self.segments if s.cached)

    @property
    def duration_sec(self) -> float:
        return self.mix.length_samples / self.sample_rate


def _effective_checkpoint(backend: SynthBackend, voice: VoiceProfile) -> str:
    """The checkpoint hash that keys the render.

    A backend with a loaded checkpoint must match the voice's pin: a voice is only
    meaningful against the checkpoint it was sampled for (ARCHITECTURE.md §4), and the fix
    is ``voice reproject``, not rendering anyway. The stub has no checkpoint, so it takes
    the voice's pin (or a fixed placeholder) — its ``backend_id`` in the key is what keeps
    its audio apart from a real render's.
    """
    mine = backend.checkpoint_sha256
    if mine is None:
        return voice.checkpoint or "none"
    if voice.checkpoint is not None and voice.checkpoint != mine:
        raise SingError(
            f"voice {voice.name!r} is pinned to checkpoint {voice.checkpoint[:12]}... but the "
            f"backend loaded {mine[:12]}... — run `signalml voice reproject`, not a render"
        )
    return mine


def _score_id(score_path: Path) -> str:
    """``songs/<id>/score.json`` is named by its folder; a standalone file by its stem."""
    return score_path.parent.name if score_path.stem == "score" and score_path.parent.name \
        else score_path.stem


def _render_or_reuse(
    *,
    segment: Segment,
    inputs: RenderInputs,
    backend: SynthBackend,
    voice: VoiceProfile,
    profile: AudioProfile,
    data_root: Path,
    score_id: str,
    force: bool,
) -> tuple[np.ndarray, SegmentOutcome]:
    sr = profile.sample_rate
    key = inputs.cache_key()
    record = None if force else find_cached(data_root, inputs)
    if record is not None:
        audio, file_sr = sf.read(str(artifact_path(data_root, record, "audio")), dtype="float32")
        if file_sr != sr or audio.ndim != 1:
            raise SingError(
                f"cached render {key[:16]} is {file_sr} Hz / {audio.ndim}-D, expected mono "
                f"{sr} Hz — the cache is corrupt (profiles must never mix); delete it or --force"
            )
        return audio, SegmentOutcome(segment.index, key, True, len(audio) / sr, 0.0)

    started = time.perf_counter()
    result = backend.render_segment(
        SegmentRequest(
            segment=segment,
            voice=voice.name,
            embedding=voice.embedding,
            profile=profile,
            seed=inputs.seed,
        )
    )
    elapsed = time.perf_counter() - started
    audio = np.asarray(result.audio, dtype=np.float32)
    expected = int(round(segment.duration * sr))
    if audio.ndim != 1 or len(audio) != expected:
        raise SingError(
            f"backend {backend.backend_id} returned shape {audio.shape} for segment "
            f"{segment.index}; expected {expected} mono samples at {sr} Hz"
        )

    directory = render_dir(data_root, key)
    directory.mkdir(parents=True, exist_ok=True)
    sf.write(str(directory / AUDIO_ARTIFACT), audio, sr, subtype="FLOAT")
    save_variance(data_root, key, result.variance)
    # Record last: find_cached keys off record.json, so a crash above leaves no half-render
    # that could be served.
    save_record(
        data_root,
        new_record(
            inputs,
            score_id=score_id,
            segment_index=segment.index,
            note_ids=[n.id for n in segment.notes if n.id is not None],
            artifacts={"audio": AUDIO_ARTIFACT, "variance": VARIANCE_ARTIFACT},
            notes="STUB backend: placeholder tones, not a voice" if backend.is_stub else "",
            elapsed_sec=elapsed,
            audio_sec=len(audio) / sr,
        ),
    )
    return audio, SegmentOutcome(segment.index, key, False, len(audio) / sr, elapsed)


def sing(
    score_path: str | Path,
    voice_ref: str | Path,
    *,
    backend: SynthBackend,
    backing_path: str | Path | None = None,
    out_path: str | Path | None = None,
    data_root: str | Path | None = None,
    profile_name: str | None = None,
    seed: int = 0,
    min_rest_sec: float = DEFAULT_MIN_REST_SEC,
    mix: MixConfig | None = None,
    force: bool = False,
) -> SingResult:
    """Render ``score_path`` with ``voice_ref`` and write the (mixed) mono WAV."""
    # Imported here, not at module level: studio.api imports ``signalml.synth``, so a
    # top-level import would be circular. It is the one definition of the config hash, and
    # sharing it is what keeps this command's keys equal to the Studio's cost bar.
    from ..studio.api import config_fingerprint

    root = resolve_data_root(data_root)
    profile = active_profile(profile_name)
    sr = profile.sample_rate
    score_file = Path(score_path)

    score = load_score(score_file)
    if problems := score.phone_set_problems():
        raise SingError(f"{score_file} is not a valid score: " + "; ".join(problems))
    voice = load_voice(voice_ref, root)
    checkpoint = _effective_checkpoint(backend, voice)
    config_sha256 = config_fingerprint(profile)
    score_id = _score_id(score_file)

    segments = split_segments(score, min_rest_sec=min_rest_sec)
    placed: list[tuple[int, np.ndarray]] = []
    outcomes: list[SegmentOutcome] = []
    for segment in segments:
        inputs = RenderInputs(
            segment_hash=segment.content_hash,
            voice=voice.name,
            embedding_sha256=voice.embedding_sha256,
            checkpoint_sha256=checkpoint,
            audio_profile=profile.name,
            seed=seed,
            config_sha256=config_sha256,
            backend=backend.backend_id,
        )
        audio, outcome = _render_or_reuse(
            segment=segment, inputs=inputs, backend=backend, voice=voice, profile=profile,
            data_root=root, score_id=score_id, force=force,
        )
        placed.append((int(round(segment.start * sr)), audio))
        outcomes.append(outcome)

    vocal = np.zeros(max(offset + len(audio) for offset, audio in placed), dtype=np.float32)
    for offset, audio in placed:
        vocal[offset:offset + len(audio)] += audio  # segments never overlap (rest-split)

    backing = None
    if backing_path is not None:
        if not Path(backing_path).is_file():
            raise SingError(f"backing track not found: {backing_path}")
        backing, _ = load_audio(backing_path, profile.audio_config())  # -> mono, profile rate

    mixed, stats = mixdown(vocal, sr, backing, mix)

    out = Path(out_path) if out_path else root / OUT_DIRNAME / f"{score_id}_{voice.name}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), mixed, sr, subtype="FLOAT")
    return SingResult(
        out_path=out,
        sample_rate=sr,
        audio_profile=profile.name,
        seed=seed,
        backend_id=backend.backend_id,
        is_stub=backend.is_stub,
        mix=stats,
        segments=outcomes,
    )
