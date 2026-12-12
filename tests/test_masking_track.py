"""Masking track (Q12) and its mel helper - offline, synthetic audio."""

from __future__ import annotations

import random

import librosa
import numpy as np
import pytest

from signalml.config import active_profile
from signalml.pipeline.features import mels_from_chunks
from signalml.tasks.masking import (
    augment_with_pitch,
    build_class_chunks,
    generate_masking_dataset,
    mix_aligned_subset,
    mix_random_background,
)

SR = active_profile("dev").sample_rate


@pytest.mark.parametrize("profile", ["dev", "prod"])
def test_mels_are_built_for_the_profiles_rate(profile):
    """A 1 kHz tone peaks in the band around 1 kHz. librosa's implied 22.05 kHz put it
    near 500 Hz at 44.1 kHz, and the profile's fmax was ignored."""
    prof = active_profile(profile)
    sr, cfg = prof.sample_rate, prof.spectrogram_config()
    t = np.arange(sr) / sr
    (mel,) = mels_from_chunks([np.sin(2 * np.pi * 1000.0 * t).astype(np.float32)], cfg,
                              sr=sr)
    edges = librosa.mel_frequencies(n_mels=cfg.n_mels + 2, fmax=cfg.fmax or sr / 2)
    peak_hz = edges[1:-1][int(mel.mean(axis=1).argmax())]  # band centres
    assert abs(peak_hz - 1000.0) < 100.0


def test_random_steps_take_an_explicit_rng():
    a = [np.full(8, v, dtype=np.float32) for v in range(6)]
    b = [np.full(8, 10.0 * v, dtype=np.float32) for v in range(6)]
    with pytest.raises(TypeError):
        mix_random_background(a, b)  # no unseeded fallback
    with pytest.raises(TypeError):
        mix_aligned_subset(a, b, 0.5)
    with pytest.raises(TypeError):
        generate_masking_dataset({"x": a}, {"y": b}, label="m", sr=SR)
    with pytest.raises(ValueError, match="rng"):
        augment_with_pitch(a, SR)
    assert len(augment_with_pitch(a, SR, enabled=False)) == len(a)  # nothing random

    def run():
        return mix_aligned_subset(a, b, 0.5, rng=random.Random(7))

    assert all(np.array_equal(x, y) for x, y in zip(run(), run()))  # reproducible


def test_class_chunks_need_an_rng_only_to_augment(tmp_path):
    cfg = active_profile("dev").audio_config()
    with pytest.raises(ValueError, match="rng"):
        build_class_chunks(tmp_path, 1.0, cfg)
    assert build_class_chunks(tmp_path, 1.0, cfg, pitch_augment=False) == {}
