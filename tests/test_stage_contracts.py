"""Cross-stage contract tests (B4) - offline, CPU-only, every backend injected.

The per-stage test files each hand-build the *previous* stage's output. That proves a
stage reads what its fixture says, not what its predecessor actually writes - the exact
seam that breaks first on the rig. This file runs the real stages back to back
(separate -> clean -> features -> align -> transcribe -> dataset build) with only the
heavy backends faked (Demucs, MFA, the note transcriber) and pins down:

* the handoff: each stage consumes the artifacts the previous *real* stage wrote;
* ``status.*``: a stage flips its own flag and no other one;
* ``analysis.json``: sections accumulate, a re-run never drops a neighbour's section;
* idempotency: a second full pass changes nothing on disk (byte-for-byte) and never
  builds a backend; ``dataset build`` is a pure function of manifest + recipe;
* a failure leaves its flag unset (so it is retried) without touching other songs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from praatio import textgrid as praatio_tg

from signalml.config import active_profile
from signalml.manifest import Manifest, scan_directory
from signalml.stages.align import align
from signalml.stages.clean import clean
from signalml.stages.common import song_dir
from signalml.stages.dataset import DatasetRecipe, SegmentationCfg, build
from signalml.stages.features import features
from signalml.stages.separate import STEM_NAMES, separate
from signalml.stages.transcribe import Note
from signalml.stages.transcribe import run as transcribe

DEV = active_profile("dev")
STEM_SR = 44100
SECONDS = 2.0
FLAGS = ("separated", "cleaned", "aligned", "featurized", "transcribed")

# phones inside the 2 s clip, with a >0.4 s gap so the dataset splits them
PHONES = [(0.1, 0.3, "ʃ"), (0.3, 0.7, "aj"), (0.7, 0.9, "n"),
          (1.3, 1.5, "s"), (1.5, 1.9, "t")]
WORDS = [(0.1, 0.9, "shine"), (1.3, 1.9, "stay")]


def _tone(hz: float) -> np.ndarray:
    t = np.linspace(0, SECONDS, int(SECONDS * STEM_SR), endpoint=False)
    return (0.1 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


class FakeSeparator:
    """Stands in for Demucs: the 'vocals' stem is the song's own tone, stereo @44.1k."""

    def __init__(self):
        self.builds = 0
        self.calls: list[Path] = []

    def factory(self):
        self.builds += 1
        return self

    def __call__(self, path):
        self.calls.append(Path(path))
        # re-synthesise at the stem rate so clean really has to resample
        hz = 220.0 if "alice" in Path(path).name else 330.0
        vocals = np.stack([_tone(hz), _tone(hz)])
        stems = {n: (vocals if n == "vocals" else np.zeros_like(vocals))
                 for n in STEM_NAMES}
        return stems, STEM_SR, {"model": "fake", "device": "cpu", "sample_rate": STEM_SR}


class FakeTranscriber:
    name = "fake/v1"

    def __init__(self):
        self.calls = 0

    def transcribe(self, wav, work_dir):
        self.calls += 1
        return [Note(start=0.1, end=0.9, midi=60.0), Note(start=1.3, end=1.9, midi=62.0)]


def write_textgrid(path: Path, words, phones, max_t: float) -> Path:
    tg = praatio_tg.Textgrid()
    tg.addTier(praatio_tg.IntervalTier("words", words, 0, max_t))
    tg.addTier(praatio_tg.IntervalTier("phones", phones, 0, max_t))
    path.parent.mkdir(parents=True, exist_ok=True)
    tg.save(str(path), format="long_textgrid", includeBlankSpaces=True)
    return path


def chain_mfa_runner(cmd):
    """Fake `mfa align` that emits the phones/words this file's PHONES describe."""
    i = cmd.index("align")
    corpus, out_dir = Path(cmd[i + 2]), Path(cmd[i + 5])
    for spk in corpus.iterdir():
        if spk.is_dir():
            write_textgrid(out_dir / spk.name / f"{spk.name}.TextGrid",
                           words=WORDS, phones=PHONES, max_t=SECONDS)


def recipe() -> DatasetRecipe:
    return DatasetRecipe.model_validate({
        "name": "chain", "trainer": "acoustic", "profile": "dev",
        "filters": {"min_align_score": 0.0, "exclude_processing": []},
        "segmentation": SegmentationCfg(
            split_gap_sec=0.4, min_clip_sec=0.3, max_clip_sec=15.0,
            pad_sec=0.1, inner_sp_min_sec=0.05).model_dump(),
        "test_clips_per_speaker": 1,
    })


def snapshot(root: Path) -> dict[str, str]:
    """relative path -> sha256 for every file under ``root`` (the byte-level state)."""
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*")) if p.is_file()
    }


def flags(root: Path) -> dict[str, dict[str, bool]]:
    return {r.id: {f: getattr(r.status, f) for f in FLAGS}
            for r in Manifest.for_data_root(root).records}


def analysis(root: Path, sid: str) -> dict:
    return json.loads((song_dir(root, sid) / "analysis.json").read_text(encoding="utf-8"))


@pytest.fixture()
def root(tmp_path, make_wav) -> Path:
    r = tmp_path / "dr"
    # scan after each file lands: a scan tags every *new* file in raw/ with the singer
    for singer, hz in (("alice", 220.0), ("bella", 330.0)):
        make_wav(r / "raw" / f"{singer}.wav", seconds=0.5, hz=hz)
        (r / "raw" / f"{singer}.txt").write_text("shine\nstay\n", encoding="utf-8")
        m, _ = scan_directory(r, language="en", gender="F", singer=singer)
        m.save()
    return r


def run_chain(root: Path, sep: FakeSeparator, tr: FakeTranscriber) -> dict:
    return {
        "separate": separate(root, separator_factory=sep.factory),
        "clean": clean(root, profile=DEV),
        "features": features(root, profile=DEV),
        "align": align(root, runner=chain_mfa_runner),
        "transcribe": transcribe(root, backend=tr),
    }


class TestChain:
    def test_handoff_status_and_artifacts(self, root):
        ids = [r.id for r in Manifest.for_data_root(root).records]
        assert len(ids) == 2
        assert all(not any(f.values()) for f in flags(root).values())

        sep, tr = FakeSeparator(), FakeTranscriber()
        expected_after = {
            "separate": ("separated",),
            "clean": ("separated", "cleaned"),
            "features": ("separated", "cleaned", "featurized"),
            "align": ("separated", "cleaned", "featurized", "aligned"),
            "transcribe": FLAGS,
        }
        stages = {
            "separate": lambda: separate(root, separator_factory=sep.factory),
            "clean": lambda: clean(root, profile=DEV),
            "features": lambda: features(root, profile=DEV),
            "align": lambda: align(root, runner=chain_mfa_runner),
            "transcribe": lambda: transcribe(root, backend=tr),
        }
        for name, go in stages.items():
            summary = go()
            assert not summary.failed, (name, summary.failed)
            # a stage flips ITS flag and no other one
            for sid, f in flags(root).items():
                assert {k for k, v in f.items() if v} == set(expected_after[name]), (name, sid)

        for sid in ids:
            sdir = song_dir(root, sid)
            # each file the next stage needs was written by the real previous stage
            assert (sdir / "stems" / "vocals.wav").exists()
            info = sf.info(str(sdir / "clean" / "vocals.wav"))
            assert (info.samplerate, info.channels) == (DEV.sample_rate, 1)
            npz = np.load(sdir / "features" / "vocals.npz")
            assert {"mel", "f0"} <= set(npz.files)
            assert (sdir / "align" / "phones.json").exists()
            assert (sdir / "transcribe" / "notes.json").exists()

            a = analysis(root, sid)
            assert {"separate", "clean", "features", "align", "transcribe"} <= set(a)
            assert a["clean"]["profile"] == "dev"
            assert a["features"]["profile"] == "dev"
            # align's score is derived from clean's silence map: the seam between them
            assert a["align"]["align_score"] is not None
            # transcribe's coverage is derived from align's phones.json
            assert a["transcribe"]["note_coverage"] is not None

        # align stored its score on the manifest record, not only in analysis.json
        for rec in Manifest.for_data_root(root).records:
            assert rec.quality.align_score == analysis(root, rec.id)["align"]["align_score"]

    def test_dataset_consumes_what_the_real_stages_wrote(self, root):
        run_chain(root, FakeSeparator(), FakeTranscriber())
        summary = build(root, recipe=recipe())
        assert not summary.skipped, summary.skipped
        assert summary.clips >= 2 and sorted(summary.songs_used) == ["sng_0001", "sng_0002"]
        for spk in ("alice-en", "bella-en"):
            assert (summary.out_dir / spk / "transcriptions.csv").exists()
        assert (summary.out_dir / "config_acoustic.yaml").exists()

    def test_second_full_pass_changes_nothing(self, root):
        sep, tr = FakeSeparator(), FakeTranscriber()
        run_chain(root, sep, tr)
        build(root, recipe=recipe())
        before = snapshot(root)
        builds, sep_calls, tr_calls = sep.builds, len(sep.calls), tr.calls

        again = run_chain(root, sep, tr)
        for name, summary in again.items():
            produced = [getattr(summary, k) for k in
                        ("separated", "cleaned", "featurized", "aligned", "transcribed")
                        if hasattr(summary, k)]
            assert not any(produced), (name, produced)
            assert not summary.failed
        # nothing was re-run: no backend built or called ...
        assert (sep.builds, len(sep.calls), tr.calls) == (builds, sep_calls, tr_calls)
        # ... and not one byte on disk moved (manifest, wavs, npz, json, dataset)
        assert snapshot(root) == before

    def test_forced_rerun_is_deterministic_and_keeps_other_sections(self, root):
        run_chain(root, FakeSeparator(), FakeTranscriber())
        sid = "sng_0001"
        before = analysis(root, sid)
        clean_wav = song_dir(root, sid) / "clean" / "vocals.wav"
        wav_before = clean_wav.read_bytes()

        assert features(root, profile=DEV, force=True).featurized == ["sng_0001", "sng_0002"]
        assert clean(root, profile=DEV, force=True).cleaned == ["sng_0001", "sng_0002"]

        after = analysis(root, sid)
        # forcing two stages must not drop (or rewrite) anyone else's section
        for section in ("separate", "align", "transcribe"):
            assert after[section] == before[section]
        assert set(after) == set(before)
        assert clean_wav.read_bytes() == wav_before  # same input + config -> same audio

    def test_dataset_build_is_a_pure_function(self, root):
        run_chain(root, FakeSeparator(), FakeTranscriber())
        first = build(root, recipe=recipe())
        a = snapshot(first.out_dir)
        with pytest.raises(FileExistsError):
            build(root, recipe=recipe())  # never silently clobbers
        assert snapshot(first.out_dir) == a  # ... and the refusal touched nothing
        second = build(root, recipe=recipe(), force=True)
        assert snapshot(second.out_dir) == a


class TestFailureIsolation:
    def test_failed_song_keeps_its_flag_unset_and_is_retried(self, root):
        sep = FakeSeparator()
        separate(root, separator_factory=sep.factory)
        victim = song_dir(root, "sng_0002") / "stems" / "vocals.wav"
        saved = victim.read_bytes()
        victim.unlink()

        summary = clean(root, profile=DEV)
        assert summary.cleaned == ["sng_0001"] and list(summary.failed) == ["sng_0002"]
        f = flags(root)
        assert f["sng_0001"]["cleaned"] and not f["sng_0002"]["cleaned"]
        # no analysis section claims work that did not finish
        assert "clean" not in analysis(root, "sng_0002") \
            if (song_dir(root, "sng_0002") / "analysis.json").exists() else True

        victim.write_bytes(saved)  # heal, then the same command picks it up
        retry = clean(root, profile=DEV)
        assert retry.cleaned == ["sng_0002"] and retry.skipped == ["sng_0001"]
        assert flags(root)["sng_0002"]["cleaned"]

    def test_downstream_stage_ignores_songs_that_missed_the_upstream_one(self, root):
        """features/align/transcribe work from flags, never from stray files."""
        separate(root, separator_factory=FakeSeparator().factory)
        clean(root, profile=DEV, limit=1)  # only sng_0001 cleaned
        summary = features(root, profile=DEV)
        assert summary.featurized == ["sng_0001"] and summary.skipped == ["sng_0002"]
        assert not (song_dir(root, "sng_0002") / "features").exists()
        a = align(root, runner=chain_mfa_runner)
        assert a.aligned == ["sng_0001"] and a.skipped == ["sng_0002"]
        t = transcribe(root, backend=FakeTranscriber())
        assert t.transcribed == ["sng_0001"] and t.skipped == ["sng_0002"]
        assert flags(root)["sng_0002"] == {
            "separated": True, "cleaned": False, "aligned": False,
            "featurized": False, "transcribed": False}

    def test_align_failure_for_one_song_does_not_flag_it(self, root):
        separate(root, separator_factory=FakeSeparator().factory)
        clean(root, profile=DEV)

        def only_first(cmd):  # MFA "fails" on sng_0002 (no TextGrid emitted)
            i = cmd.index("align")
            corpus, out_dir = Path(cmd[i + 2]), Path(cmd[i + 5])
            write_textgrid(out_dir / "sng_0001" / "sng_0001.TextGrid",
                           words=WORDS, phones=PHONES, max_t=SECONDS)
            assert (corpus / "sng_0002").is_dir()

        summary = align(root, runner=only_first)
        assert summary.aligned == ["sng_0001"] and list(summary.failed) == ["sng_0002"]
        assert flags(root)["sng_0002"]["aligned"] is False
        assert not (song_dir(root, "sng_0002") / "align" / "phones.json").exists()
        # the next run retries exactly the failed song
        retry = align(root, runner=chain_mfa_runner)
        assert retry.aligned == ["sng_0002"] and retry.skipped == ["sng_0001"]
