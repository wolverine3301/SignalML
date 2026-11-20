"""CLI wiring contracts (B4) - offline, CPU-only.

``tests/test_cli.py`` covers a handful of commands; most stage commands were only ever
exercised through their Python entry points, so a renamed argument or a wrong exit code
would surface on the rig. These tests drive ``signalml.cli.main`` for the commands that
had no CLI-level test and pin: exit codes, the one-line summary a human (and the rig
runbooks) read, stderr for failures, and that re-running is a no-op.
"""

from __future__ import annotations

import json

import pytest
import yaml

from signalml.cli import main
from signalml.manifest import Manifest, scan_directory
from signalml.stages.common import song_dir, update_analysis

PHONES = [
    {"ph": "ʃ", "start": 0.5, "end": 0.8, "word": "shine", "stress": None},
    {"ph": "aj", "start": 0.8, "end": 1.2, "word": "shine", "stress": None},
    {"ph": "n", "start": 1.25, "end": 1.6, "word": "shine", "stress": None},
    {"ph": "s", "start": 2.6, "end": 3.0, "word": "stay", "stress": None},
    {"ph": "t", "start": 3.0, "end": 3.4, "word": "stay", "stress": None},
]


def _song(root, make_wav, *, cleaned=True, aligned=False, singer="alice", seconds=4.0):
    """One scanned song, clean vocal on disk (dev profile)."""
    hz = 200.0 + sum(ord(c) for c in singer) % 300
    make_wav(root / "raw" / f"{singer}.wav", seconds=1.0, hz=hz)
    manifest, new = scan_directory(root, language="en", gender="F", singer=singer)
    rec = new[0]
    rec.status.separated = True
    rec.status.cleaned = cleaned
    rec.status.aligned = aligned
    rec.quality.align_score = 0.9
    manifest.upsert(rec)
    manifest.save()
    sdir = song_dir(root, rec.id)
    if cleaned:
        make_wav(sdir / "clean" / "vocals.wav", seconds=seconds)
        update_analysis(sdir, "clean", {"profile": "dev"})
    if aligned:
        (sdir / "align").mkdir(parents=True, exist_ok=True)
        (sdir / "align" / "phones.json").write_text(json.dumps({
            "phone_set": "mfa_ipa/en_v1", "aligner": "mfa", "language": "en",
            "phones": PHONES}, ensure_ascii=False), encoding="utf-8")
    return rec.id


def _recipe(tmp_path, name="cli1"):
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump({
        "name": name, "trainer": "acoustic", "profile": "dev",
        "filters": {"min_align_score": 0.5, "exclude_processing": []},
        "segmentation": {"split_gap_sec": 0.4, "min_clip_sec": 0.5, "max_clip_sec": 15.0,
                         "pad_sec": 0.15, "inner_sp_min_sec": 0.05},
        "test_clips_per_speaker": 1,
    }), encoding="utf-8")
    return path


def _flags(root):
    return {r.id: r.status.model_dump() for r in Manifest.for_data_root(root).records}


class TestFeaturesCli:
    def test_runs_then_is_a_noop(self, tmp_path, make_wav, capsys):
        root = tmp_path / "dr"
        sid = _song(root, make_wav, seconds=2.0)
        argv = ["features", "--data-root", str(root), "--profile", "dev"]
        assert main(argv) == 0
        assert "features: 1 featurized, 0 skipped, 0 failed" in capsys.readouterr().out
        assert (song_dir(root, sid) / "features" / "vocals.npz").exists()
        assert _flags(root)[sid]["featurized"] is True

        assert main(argv) == 0
        assert "features: 0 featurized, 1 skipped, 0 failed" in capsys.readouterr().out
        assert main(argv + ["--force"]) == 0
        assert "1 featurized" in capsys.readouterr().out

    def test_failure_is_exit_1_on_stderr_and_leaves_the_flag_unset(
            self, tmp_path, make_wav, capsys):
        root = tmp_path / "dr"
        sid = _song(root, make_wav, seconds=2.0)
        (song_dir(root, sid) / "clean" / "vocals.wav").unlink()
        assert main(["features", "--data-root", str(root), "--profile", "dev"]) == 1
        cap = capsys.readouterr()
        assert f"FAILED {sid}" in cap.err
        assert _flags(root)[sid]["featurized"] is False

    def test_limit_is_honoured(self, tmp_path, make_wav, capsys):
        root = tmp_path / "dr"
        _song(root, make_wav, singer="alice", seconds=2.0)
        _song(root, make_wav, singer="bella", seconds=2.0)
        assert main(["features", "--data-root", str(root), "--profile", "dev",
                     "--limit", "1"]) == 0
        # the second song is not "skipped" - it is simply not reached this run
        assert sum(f["featurized"] for f in _flags(root).values()) == 1


class TestIdleStages:
    """On an empty data root every stage command must exit 0 and say it did nothing -
    and must not import torch / build a model to find that out."""

    @pytest.mark.parametrize("argv, needle", [
        (["quality"], "quality: 0 measured"),
        (["dereverb"], "dereverb: 0 de-reverbed"),
        (["transcribe"], "transcribe: 0 song(s)"),
        (["lyrics"], "lyrics: 0 written"),
        (["lyrics", "--check"], "lyrics --check: 0 checked"),
        (["lyrics", "--resolve"], "lyrics --resolve: 0 resolved"),
        (["lyrics", "--scrub"], "lyrics --scrub: 0 transcript(s)"),
        (["features"], "features: 0 featurized"),
        (["align"], "align: 0 aligned"),
    ])
    def test_idle(self, tmp_path, capsys, argv, needle):
        assert main([*argv, "--data-root", str(tmp_path)]) == 0
        assert needle in capsys.readouterr().out
        assert not (tmp_path / "songs").exists()  # idle must not create work dirs


class TestTranscribeCli:
    def test_failure_is_reported_and_status_untouched(self, tmp_path, make_wav, capsys):
        root = tmp_path / "dr"
        sid = _song(root, make_wav, aligned=True)
        (song_dir(root, sid) / "clean" / "vocals.wav").unlink()  # backend never reached
        assert main(["transcribe", "--data-root", str(root)]) == 1
        assert f"FAILED {sid}" in capsys.readouterr().err
        assert _flags(root)[sid]["transcribed"] is False

    def test_unaligned_songs_are_skipped_not_failed(self, tmp_path, make_wav, capsys):
        root = tmp_path / "dr"
        _song(root, make_wav, aligned=False)
        assert main(["transcribe", "--data-root", str(root)]) == 0
        assert "1 skipped" in capsys.readouterr().out


class TestDatasetCli:
    def test_build_and_rebuild_contract(self, tmp_path, make_wav, capsys):
        root = tmp_path / "dr"
        _song(root, make_wav, aligned=True)
        recipe = _recipe(tmp_path)
        argv = ["dataset", "build", "--data-root", str(root), "--recipe", str(recipe)]

        assert main(argv) == 0
        out = capsys.readouterr().out
        assert "dataset build: 2 clip(s)" in out and "from 1 song(s)" in out
        built = root / "datasets" / "cli1"
        assert (built / "alice-en" / "transcriptions.csv").exists()
        assert (built / "config_acoustic.yaml").exists()
        before = {p.relative_to(built).as_posix(): p.read_bytes()
                  for p in sorted(built.rglob("*")) if p.is_file()}

        # a rebuild without --force must refuse, say so, and leave the dataset alone
        assert main(argv) != 0
        assert "--force" in capsys.readouterr().err
        assert {p.relative_to(built).as_posix(): p.read_bytes()
                for p in sorted(built.rglob("*")) if p.is_file()} == before

        # --force rebuilds the identical dataset (pure function of manifest + recipe)
        assert main([*argv, "--force"]) == 0
        assert {p.relative_to(built).as_posix(): p.read_bytes()
                for p in sorted(built.rglob("*")) if p.is_file()} == before

    def test_nothing_to_build_is_exit_1_with_the_reason(self, tmp_path, make_wav, capsys):
        root = tmp_path / "dr"
        _song(root, make_wav, aligned=False)  # not aligned -> not eligible
        assert main(["dataset", "build", "--data-root", str(root),
                     "--recipe", str(_recipe(tmp_path))]) == 1
        cap = capsys.readouterr()
        assert "0 clip(s)" in cap.out and "SKIPPED" in cap.err

    def test_variance_config_on_an_unbuilt_dataset_is_exit_1(self, tmp_path, capsys):
        assert main(["dataset", "variance-config", "--dataset", "nope",
                     "--data-root", str(tmp_path)]) == 1
        assert "variance-config" in capsys.readouterr().err


class TestManifestCli:
    def test_set_corpus_is_idempotent_and_force_retags(self, tmp_path, make_wav, capsys):
        root = tmp_path / "dr"
        sid = _song(root, make_wav)
        base = ["manifest", "set-corpus", "--data-root", str(root)]
        assert main([*base, "own"]) == 0
        assert "1 record(s) tagged 'own'" in capsys.readouterr().out
        assert Manifest.for_data_root(root).get(sid).meta.corpus == "own"

        assert main([*base, "other"]) == 0  # already tagged: left alone without --force
        assert "0 record(s)" in capsys.readouterr().out
        assert Manifest.for_data_root(root).get(sid).meta.corpus == "own"

        assert main([*base, "other", "--force"]) == 0
        assert Manifest.for_data_root(root).get(sid).meta.corpus == "other"

    def test_retag_rerun_changes_nothing(self, tmp_path, make_wav, capsys):
        root = tmp_path / "dr"
        _song(root, make_wav)
        assert main(["manifest", "retag", "--data-root", str(root)]) == 0
        capsys.readouterr()
        before = (root / "manifest.jsonl").read_bytes()
        assert main(["manifest", "retag", "--data-root", str(root)]) == 0
        assert "0 change(s)" in capsys.readouterr().out
        assert (root / "manifest.jsonl").read_bytes() == before


class TestTrainStatusCli:
    def test_missing_trainer_venv_is_a_clean_error_not_a_traceback(self, tmp_path, capsys):
        cfg = tmp_path / "train.yaml"
        cfg.write_text(yaml.safe_dump({"trainer_dir": str(tmp_path / "trainer"),
                                       "trainer_python": str(tmp_path / "no" / "python")}),
                       encoding="utf-8")
        rc = main(["train", "status", "--exp", "run1", "--train-config", str(cfg)])
        assert rc == 1
        assert "bootstrap_rig" in capsys.readouterr().out
