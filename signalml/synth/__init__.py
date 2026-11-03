"""S8 inference: score.json + voice profile -> vocal WAV (+ mixdown).

Contract: docs/PIPELINE_AND_CONTRACTS.md §S8.

- :mod:`signalml.synth.render` — render addressing, provenance and the segment cache
  (D12). Model-free on purpose: the unit S8 renders is a *segment*, not a song, so
  targeted re-rendering stays possible whatever method P8 ends up using.
- :mod:`signalml.synth.backend` — the model call behind an injectable interface, plus a
  deterministic stub so the plumbing is testable before any checkpoint exists.
- :mod:`signalml.synth.mixdown` — vocal + optional backing track -> one mono mix.
- :mod:`signalml.synth.sing` — the orchestration behind ``signalml sing``.
"""

from .backend import BACKENDS, SegmentRequest, SegmentResult, StubBackend, SynthBackend
from .mixdown import MixConfig, MixStats, mixdown
from .render import (
    RENDER_KEY_VERSION,
    RENDER_RECORD_FORMAT,
    VARIANCE_FORMAT,
    RenderInputs,
    RenderRecord,
    VarianceTrack,
    artifact_path,
    find_cached,
    iter_records,
    load_record,
    load_variance,
    new_record,
    render_dir,
    renders_root,
    save_record,
    save_variance,
)
from .sing import SingError, SingResult, VoiceProfile, load_voice, sing

__all__ = [
    "BACKENDS",
    "MixConfig",
    "MixStats",
    "SegmentRequest",
    "SegmentResult",
    "SingError",
    "SingResult",
    "StubBackend",
    "SynthBackend",
    "VoiceProfile",
    "load_voice",
    "mixdown",
    "sing",
    "RENDER_KEY_VERSION",
    "RENDER_RECORD_FORMAT",
    "VARIANCE_FORMAT",
    "RenderInputs",
    "RenderRecord",
    "VarianceTrack",
    "artifact_path",
    "find_cached",
    "iter_records",
    "load_record",
    "load_variance",
    "new_record",
    "render_dir",
    "renders_root",
    "save_record",
    "save_variance",
]
