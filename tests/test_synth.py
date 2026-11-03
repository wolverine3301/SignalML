"""P8 plumbing: the ``signalml sing`` CLI, the backend interface, the mixdown.

CPU-only and offline, against the stub backend (deterministic, seeded). The load-bearing
properties: the golden path produces a mono WAV at the profile's rate; renders cache and a
cache hit is bit-identical; everything that changes audio changes the cache key; and the
mix handles length mismatch and level.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from signalml.cli import main
from signalml.config import active_profile
from signalml.score import load_score, split_segments
from signalml.synth import (
    BACKENDS,
    RENDER_KEY_VERSION,
    MixConfig,
    RenderInputs,
    SegmentRequest,
    SingError,
    StubBackend,
    SynthBackend,
    load_voice,
    mixdown,
    sing,
)
from signalml.synth.mixdown import measure_lufs

FIXTURES = Path(__file__).parent / "fixtures"
SCORE = FIXTURES / "score_two_phrases.json"
VOICE_DIR = FIXTURES / "voices" / "lumen"


def _tone(sr: int, seconds: float, hz: float = 220.0, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


@pytest.fixture()
def root(tmp_path):
    """A data root whose voice bank holds the fixture voice ``lumen``."""
    shutil.copytree(VOICE_DIR, tmp_path / "voices" / "lumen")
    return tmp_path


@pytest.fixture()
def backing_wav(tmp_path):
    """A backing track at a *different* rate and longer than the score: 6 s @ 44.1 kHz."""
    path = tmp_path / "backing.wav"
    sf.write(str(path), _tone(44100, 6.0, hz=110.0, amp=0.1), 44100)
    return path


class CountingBackend:
    """Wraps the stub, counting calls — the injected-backend seam under test."""

    backend_id = "counting/1"
    checkpoint_sha256 = None
    is_stub = True

    def __init__(self):
        self.inner = StubBackend()
        self.calls: list[int] = []

    def render_segment(self, request: SegmentRequest):
        self.calls.append(request.segment.index)
        return self.inner.render_segment(request)


# ------------------------------------------------------------------ the CLI, end to end


def test_golden_path_cli_with_backing(root, backing_wav, tmp_path, capsys):
    out = tmp_path / "out" / "mix.wav"
    rc = main(["sing", str(SCORE), "--voice", "lumen", "--backing", str(backing_wav),
               "--out", str(out), "--seed", "3", "--profile", "dev",
               "--data-root", str(root)])
    assert rc == 0
    captured = capsys.readouterr()
    assert "2 segment(s), 0 cached" in captured.out and str(out) in captured.out
    assert "placeholder" in captured.err  # the stub says what it is

    info = sf.info(str(out))
    dev = active_profile("dev")
    assert info.samplerate == dev.sample_rate  # not the backing's 44.1 kHz
    assert info.channels == 1 and info.subtype == "FLOAT"
    y, _ = sf.read(str(out), dtype="float32")
    assert len(y) == pytest.approx(6.0 * dev.sample_rate, abs=2)  # backing is the longer one
    assert np.max(np.abs(y)) <= 10 ** (-1.0 / 20) + 1e-6  # under the ceiling
    assert measure_lufs(y, dev.sample_rate) is not None

    # Every phrase left a full render record: audio + variance + provenance (D12).
    records = sorted((root / "renders").glob("*/record.json"))
    assert len(records) == 2
    for rec in records:
        assert (rec.parent / "audio.wav").is_file() and (rec.parent / "variance.json").is_file()
        assert json.loads(rec.read_text(encoding="utf-8"))["inputs"]["backend"] == "stub/1"


def test_cli_without_backing_writes_default_path(root, capsys):
    rc = main(["sing", str(SCORE), "--voice", "lumen", "--data-root", str(root)])
    assert rc == 0
    out = root / "out" / "score_two_phrases_lumen.wav"
    assert out.is_file()
    y, sr = sf.read(str(out), dtype="float32")
    assert sr == active_profile("dev").sample_rate
    assert len(y) == pytest.approx(3.4 * sr, abs=2)  # the score's end, nothing appended


def test_cli_prod_profile_writes_prod_rate(root, tmp_path):
    out = tmp_path / "prod.wav"
    assert main(["sing", str(SCORE), "--voice", "lumen", "--out", str(out),
                 "--profile", "prod", "--data-root", str(root)]) == 0
    assert sf.info(str(out)).samplerate == active_profile("prod").sample_rate == 44100


def test_cli_help_documents_the_command(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["sing", "--help"])
    assert exc.value.code == 0
    text = capsys.readouterr().out
    for flag in ("--voice", "--backing", "--out", "--backend", "--seed", "--profile",
                 "--vocal-lufs", "--backing-offset-db", "--length", "--force", "--data-root"):
        assert flag in text
    assert "stub" in text and "placeholder" in text


@pytest.mark.parametrize("argv, message", [
    (["--voice", "nobody"], "voice 'nobody' not found"),
    (["--voice", "lumen", "--backing", "missing.wav"], "backing track not found"),
])
def test_cli_reports_user_errors(root, capsys, argv, message):
    assert main(["sing", str(SCORE), "--data-root", str(root), *argv]) == 1
    assert message in capsys.readouterr().err


def test_cli_rejects_an_invalid_score(root, tmp_path, capsys):
    bad = json.loads(SCORE.read_text(encoding="utf-8"))
    bad["notes"][0]["phonemes"] = ["ʃ", "not-a-phone"]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
    assert main(["sing", str(path), "--voice", "lumen", "--data-root", str(root)]) == 1
    assert "not a valid score" in capsys.readouterr().err


# --------------------------------------------------------------- cache and determinism


def test_second_run_is_all_cache_hits_and_bit_identical(root, tmp_path):
    backend = CountingBackend()
    first = sing(SCORE, "lumen", backend=backend, data_root=root, out_path=tmp_path / "a.wav")
    second = sing(SCORE, "lumen", backend=backend, data_root=root, out_path=tmp_path / "b.wav")
    assert backend.calls == [0, 1]  # the second run never called the model
    assert first.n_cached == 0 and second.n_cached == 2
    a, _ = sf.read(str(tmp_path / "a.wav"), dtype="float32")
    b, _ = sf.read(str(tmp_path / "b.wav"), dtype="float32")
    np.testing.assert_array_equal(a, b)


def test_force_rerenders_and_is_still_deterministic(root, tmp_path):
    backend = CountingBackend()
    sing(SCORE, "lumen", backend=backend, data_root=root, out_path=tmp_path / "a.wav")
    sing(SCORE, "lumen", backend=backend, data_root=root, out_path=tmp_path / "b.wav", force=True)
    assert backend.calls == [0, 1, 0, 1]
    a, _ = sf.read(str(tmp_path / "a.wav"), dtype="float32")
    b, _ = sf.read(str(tmp_path / "b.wav"), dtype="float32")
    np.testing.assert_array_equal(a, b)


def test_editing_one_phrase_rerenders_only_that_phrase(root, tmp_path):
    backend = CountingBackend()
    sing(SCORE, "lumen", backend=backend, data_root=root, out_path=tmp_path / "a.wav")
    edited = json.loads(SCORE.read_text(encoding="utf-8"))
    edited["notes"][-1]["midi"] += 2  # last note of phrase 1 only
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(edited, ensure_ascii=False), encoding="utf-8")
    result = sing(path, "lumen", backend=backend, data_root=root, out_path=tmp_path / "b.wav")
    assert backend.calls == [0, 1, 1]
    assert [s.cached for s in result.segments] == [True, False]


def test_seed_changes_the_audio_and_the_key(root, tmp_path):
    a = sing(SCORE, "lumen", backend=StubBackend(), data_root=root, seed=1,
             out_path=tmp_path / "a.wav")
    b = sing(SCORE, "lumen", backend=StubBackend(), data_root=root, seed=2,
             out_path=tmp_path / "b.wav")
    assert {s.cache_key for s in a.segments}.isdisjoint({s.cache_key for s in b.segments})
    ya, _ = sf.read(str(tmp_path / "a.wav"), dtype="float32")
    yb, _ = sf.read(str(tmp_path / "b.wav"), dtype="float32")
    assert not np.array_equal(ya, yb)


def test_voice_changes_the_audio(root, tmp_path):
    other = root / "voices" / "ember"
    shutil.copytree(VOICE_DIR, other)
    np.save(other / "embedding.npy", np.linspace(-1, 1, 16).astype(np.float32))
    sing(SCORE, "lumen", backend=StubBackend(), data_root=root, out_path=tmp_path / "a.wav")
    sing(SCORE, "ember", backend=StubBackend(), data_root=root, out_path=tmp_path / "b.wav")
    ya, _ = sf.read(str(tmp_path / "a.wav"), dtype="float32")
    yb, _ = sf.read(str(tmp_path / "b.wav"), dtype="float32")
    assert not np.array_equal(ya, yb)


def test_profiles_never_share_a_cache_entry(root, tmp_path):
    dev = sing(SCORE, "lumen", backend=StubBackend(), data_root=root, profile_name="dev",
               out_path=tmp_path / "d.wav")
    prod = sing(SCORE, "lumen", backend=StubBackend(), data_root=root, profile_name="prod",
                out_path=tmp_path / "p.wav")
    assert prod.n_cached == 0
    assert {s.cache_key for s in dev.segments}.isdisjoint({s.cache_key for s in prod.segments})


def test_a_moved_phrase_reuses_its_render(root, tmp_path):
    shifted = json.loads(SCORE.read_text(encoding="utf-8"))
    for note in shifted["notes"]:
        note["start"] += 1.0
        note["end"] += 1.0
    path = tmp_path / "shifted.json"
    path.write_text(json.dumps(shifted, ensure_ascii=False), encoding="utf-8")
    backend = CountingBackend()
    sing(SCORE, "lumen", backend=backend, data_root=root, out_path=tmp_path / "a.wav")
    result = sing(path, "lumen", backend=backend, data_root=root, out_path=tmp_path / "b.wav")
    assert result.n_cached == 2 and backend.calls == [0, 1]


def test_backend_identity_is_in_the_cache_key():
    base = dict(segment_hash="a" * 64, voice="v", embedding_sha256="b" * 64,
                checkpoint_sha256="c" * 64, audio_profile="dev", seed=0, config_sha256="d" * 64)
    assert RenderInputs(**base, backend="stub/1").cache_key() != \
        RenderInputs(**base, backend="diffsinger/1").cache_key()
    assert RENDER_KEY_VERSION >= 2  # adding the field was a key-shape change


# ----------------------------------------------------------- the backend interface


def test_stub_implements_the_protocol_and_is_registered():
    assert isinstance(StubBackend(), SynthBackend)
    assert BACKENDS["stub"] is StubBackend


def test_stub_segment_contract(root):
    profile = active_profile("dev")
    segment = split_segments(load_score(SCORE))[0]
    voice = load_voice("lumen", root)
    request = SegmentRequest(segment=segment, voice="lumen", embedding=voice.embedding,
                             profile=profile, seed=5)
    result = StubBackend().render_segment(request)
    assert result.audio.dtype == np.float32 and result.audio.ndim == 1
    assert len(result.audio) == round(segment.duration * profile.sample_rate)
    assert np.max(np.abs(result.audio)) > 0.05
    again = StubBackend().render_segment(request)
    np.testing.assert_array_equal(result.audio, again.audio)
    # The variance track is the editable intermediate: one duration per phoneme, and the
    # phrase's total duration is the segment's.
    v = result.variance
    assert v.phonemes == ["ʃ", "aj", "n", "ɪ", "ŋ"]
    assert v.duration_sec == pytest.approx(segment.duration)  # the slur lengthens 'ŋ'
    assert v.sample_rate == profile.sample_rate and v.frame_hop == profile.hop_length


def test_backend_returning_wrong_length_is_refused(root, tmp_path):
    class Broken(CountingBackend):
        def render_segment(self, request):
            result = super().render_segment(request)
            return type(result)(audio=result.audio[:-5], variance=result.variance)

    with pytest.raises(SingError, match="expected"):
        sing(SCORE, "lumen", backend=Broken(), data_root=root, out_path=tmp_path / "x.wav")
    assert not list((root / "renders").glob("*/record.json"))  # nothing half-cached


def test_voice_pinned_to_another_checkpoint_is_refused(root, tmp_path):
    class Real(CountingBackend):
        checkpoint_sha256 = "e" * 64
        is_stub = False

    with pytest.raises(SingError, match="voice reproject"):
        sing(SCORE, "lumen", backend=Real(), data_root=root, out_path=tmp_path / "x.wav")


def test_voice_resolves_by_directory_path(tmp_path):
    voice = load_voice(VOICE_DIR, tmp_path)
    assert voice.name == "lumen" and voice.embedding.shape == (16,)
    assert len(voice.embedding_sha256) == 64


# ----------------------------------------------------------------------- mixdown

SR = 22050


def _lufs(y):
    return measure_lufs(y, SR)


def test_vocal_only_is_normalised_to_target():
    vocal = _tone(SR, 3.0, amp=0.05)
    mix, stats = mixdown(vocal, SR, None, MixConfig(vocal_lufs=-20.0))
    assert _lufs(mix) == pytest.approx(-20.0, abs=0.1)
    assert len(mix) == len(vocal) and stats.backing_samples is None
    assert stats.vocal_gain_db > 0 and not stats.peak_clamped


def test_backing_sits_below_the_vocal_by_the_offset():
    vocal = _tone(SR, 3.0, 220.0, amp=0.3)
    backing = _tone(SR, 3.0, 110.0, amp=0.02)  # exported far quieter than the vocal
    cfg = MixConfig(vocal_lufs=-20.0, backing_offset_db=8.0)
    _, stats = mixdown(vocal, SR, backing, cfg)
    # Stem levels after gain, independent of how loud the files were exported.
    assert stats.vocal_lufs_before + stats.vocal_gain_db == pytest.approx(-20.0, abs=0.01)
    assert stats.backing_lufs_before + stats.backing_gain_db == pytest.approx(-28.0, abs=0.01)


def test_longer_backing_is_kept_by_default_and_vocal_is_padded():
    vocal, backing = _tone(SR, 2.0), _tone(SR, 5.0, 110.0)
    mix, stats = mixdown(vocal, SR, backing)
    assert len(mix) == len(backing) == stats.length_samples
    assert any("length mismatch" in n for n in stats.notes)
    # The tail beyond the vocal is backing only: nonzero, and quieter than the vocal part.
    head = np.sqrt(np.mean(mix[: len(vocal)] ** 2))
    tail = np.sqrt(np.mean(mix[len(vocal):] ** 2))
    assert 0 < tail < head


def test_longer_vocal_is_kept_by_default_and_backing_is_padded():
    vocal, backing = _tone(SR, 5.0), _tone(SR, 2.0, 110.0)
    mix, _ = mixdown(vocal, SR, backing)
    assert len(mix) == len(vocal)


@pytest.mark.parametrize("policy, vocal_sec, backing_sec, expected_sec", [
    ("vocal", 2.0, 5.0, 2.0),    # backing trimmed
    ("vocal", 5.0, 2.0, 5.0),    # backing padded
    ("backing", 5.0, 2.0, 2.0),  # vocal trimmed
    ("backing", 2.0, 5.0, 5.0),  # vocal padded
])
def test_length_policy_fits_the_mix(policy, vocal_sec, backing_sec, expected_sec):
    vocal, backing = _tone(SR, vocal_sec), _tone(SR, backing_sec, 110.0)
    mix, _ = mixdown(vocal, SR, backing, MixConfig(length=policy))
    assert len(mix) == int(expected_sec * SR)


def test_peak_ceiling_scales_the_whole_mix_and_keeps_balance():
    # Sparse transients: loudness-matching them to -14 LUFS overshoots the ceiling.
    vocal = np.zeros(SR * 3, dtype=np.float32)
    vocal[::SR // 4] = 1.0
    backing = _tone(SR, 3.0, 110.0, amp=0.5)
    cfg = MixConfig(vocal_lufs=-14.0, peak_ceiling_dbfs=-3.0)
    mix, stats = mixdown(vocal, SR, backing, cfg)
    assert stats.peak_clamped and stats.mix_gain_db < 0
    assert np.max(np.abs(mix)) == pytest.approx(10 ** (-3.0 / 20), rel=1e-4)
    assert stats.mix_peak_dbfs == pytest.approx(-3.0, abs=0.01)


def test_quiet_mix_is_never_turned_up_by_the_ceiling():
    mix, stats = mixdown(_tone(SR, 3.0), SR, None, MixConfig(vocal_lufs=-30.0))
    assert not stats.peak_clamped and stats.mix_gain_db == 0.0


def test_silent_and_too_short_stems_are_left_alone_and_reported():
    silent_vocal = np.zeros(SR * 2, dtype=np.float32)
    mix, stats = mixdown(silent_vocal, SR, _tone(SR, 2.0, 110.0))
    assert stats.vocal_gain_db == 0.0 and stats.vocal_lufs_before is None
    assert any("vocal too short or silent" in n for n in stats.notes)
    assert np.all(np.isfinite(mix))

    blip = _tone(SR, 0.1)  # shorter than pyloudnorm's 400 ms gating block
    mix, stats = mixdown(blip, SR, None)
    assert stats.vocal_lufs_before is None and len(mix) == len(blip)


def test_mixdown_rejects_bad_input():
    with pytest.raises(ValueError, match="mono"):
        mixdown(np.zeros((2, SR), dtype=np.float32), SR)
    with pytest.raises(ValueError, match="needs a backing"):
        mixdown(_tone(SR, 1.0), SR, None, MixConfig(length="backing"))
    with pytest.raises(ValueError, match="unknown length"):
        mixdown(_tone(SR, 1.0), SR, None, MixConfig(length="shortest"))  # type: ignore[arg-type]
