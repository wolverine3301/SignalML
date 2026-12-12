from __future__ import annotations

import json

import pytest

from signalml.manifest import (
    FileInfo,
    Manifest,
    ManifestRecord,
    resolve_data_root,
    scan_directory,
    set_corpus,
    sha256_file,
)


def _record(rid: str, sha: str = "abc") -> ManifestRecord:
    return ManifestRecord(id=rid, file=FileInfo(path=f"raw/{rid}.wav", sha256=sha))


def test_next_id_sequence(tmp_path):
    m = Manifest(tmp_path / "manifest.jsonl")
    assert m.next_id() == "sng_0001"
    m.add(_record("sng_0001"))
    m.add(_record("sng_0007"))
    assert m.next_id() == "sng_0008"


def test_next_id_never_reuses_a_left_behind_song_folder(tmp_path):
    """A record removed by hand leaves songs/<id>/ behind: a new song must not be given
    that id and inherit another song's transcript and stage outputs."""
    m = Manifest(tmp_path / "manifest.jsonl")
    m.add(_record("sng_0001"))
    for rid in ("sng_0002", "sng_0003"):
        (tmp_path / "songs" / rid / "lyrics").mkdir(parents=True)
    assert m.next_id() == "sng_0004"


def test_add_duplicate_id_raises(tmp_path):
    m = Manifest(tmp_path / "manifest.jsonl")
    m.add(_record("sng_0001"))
    with pytest.raises(ValueError):
        m.add(_record("sng_0001"))
    m.upsert(_record("sng_0001", sha="changed"))  # upsert allowed
    assert m.get("sng_0001").file.sha256 == "changed"


def test_save_load_roundtrip(tmp_path):
    path = tmp_path / "manifest.jsonl"
    m = Manifest(path)
    rec = _record("sng_0001")
    rec.meta.language = "gd"
    rec.status.separated = True
    m.add(rec)
    m.save()

    reloaded = Manifest(path)
    assert len(reloaded) == 1
    got = reloaded.get("sng_0001")
    assert got.meta.language == "gd"
    assert got.status.separated is True
    assert not path.with_suffix(".jsonl.tmp").exists()  # atomic temp cleaned up


def test_select_by_status(tmp_path):
    m = Manifest(tmp_path / "manifest.jsonl")
    a, b = _record("sng_0001", "s1"), _record("sng_0002", "s2")
    a.status.separated = True
    m.add(a)
    m.add(b)
    assert [r.id for r in m.select(separated=True)] == ["sng_0001"]
    assert [r.id for r in m.select(separated=False, aligned=False)] == ["sng_0002"]
    with pytest.raises(KeyError):
        m.select(bogus=True)


def test_lookup_by_url_and_sha(tmp_path):
    m = Manifest(tmp_path / "manifest.jsonl")
    rec = _record("sng_0001", sha="deadbeef")
    rec.source.url = "https://example.com/v"
    m.add(rec)
    assert m.by_url("https://example.com/v").id == "sng_0001"
    assert m.by_sha256("deadbeef").id == "sng_0001"
    assert m.by_url("https://example.com/other") is None


class TestSetCorpus:
    def _corpus_root(self, tmp_path, make_wav):
        root = tmp_path / "dr"
        for i, name in enumerate(("a", "b")):
            make_wav(root / "RAW" / name / "take.wav", hz=200.0 + 40 * i)
        manifest, _ = scan_directory(root, subpath="RAW")
        manifest.save()
        return root, manifest

    def test_backfills_untagged_records(self, tmp_path, make_wav):
        root, _ = self._corpus_root(tmp_path, make_wav)
        manifest, changes = set_corpus(root, corpus="Own Corpus")
        manifest.save()
        assert len(changes) == 2
        assert {r.meta.corpus for r in manifest.records} == {"own-corpus"}

    def test_leaves_tagged_records_alone_without_force(self, tmp_path, make_wav):
        root, manifest = self._corpus_root(tmp_path, make_wav)
        first = manifest.records[0]
        first.meta.corpus = "medleydb"
        manifest.upsert(first)
        manifest.save()

        manifest, changes = set_corpus(root, corpus="own")
        manifest.save()
        assert [c[0] for c in changes] == [manifest.records[1].id]
        assert manifest.get(first.id).meta.corpus == "medleydb"

        manifest, changes = set_corpus(root, corpus="own", only_untagged=False)
        manifest.save()
        assert manifest.get(first.id).meta.corpus == "own"

    def test_targets_explicit_ids(self, tmp_path, make_wav):
        root, manifest = self._corpus_root(tmp_path, make_wav)
        target = manifest.records[0].id
        manifest, changes = set_corpus(root, corpus="own", ids=[target])
        manifest.save()
        assert [c[0] for c in changes] == [target]
        assert manifest.records[1].meta.corpus is None

    def test_unknown_id_raises(self, tmp_path, make_wav):
        root, _ = self._corpus_root(tmp_path, make_wav)
        with pytest.raises(KeyError, match="sng_9999"):
            set_corpus(root, corpus="own", ids=["sng_9999"])


def test_resolve_data_root_precedence(tmp_path, monkeypatch):
    monkeypatch.delenv("SIGNALML_DATA_ROOT", raising=False)
    assert str(resolve_data_root()) == "data"
    monkeypatch.setenv("SIGNALML_DATA_ROOT", str(tmp_path / "env_root"))
    assert resolve_data_root() == tmp_path / "env_root"
    assert resolve_data_root(tmp_path / "arg_root") == tmp_path / "arg_root"


class TestScan:
    def test_scan_creates_records_with_lyrics_detection(self, tmp_path, make_wav):
        root = tmp_path / "dr"
        make_wav(root / "raw" / "songA.wav")
        (root / "raw" / "songA.txt").write_text("la la la", encoding="utf-8")
        make_wav(root / "raw" / "gaelic" / "songB.wav", hz=330)

        manifest, new = scan_directory(root, language="en")
        assert len(new) == 2
        by_song = {r.meta.song: r for r in new}

        a = by_song["songA"]
        assert a.meta.has_lyrics is True
        assert a.meta.lyrics_path == "raw/songA.txt"
        assert a.meta.language == "en"
        assert a.file.duration_sec == pytest.approx(2.0, abs=0.05)
        assert a.file.sha256 == sha256_file(root / "raw" / "songA.wav")

        b = by_song["songB"]
        assert b.meta.has_lyrics is False
        assert b.file.path == "raw/gaelic/songB.wav"  # recursive + posix-relative

    def test_scan_song_folder_convention(self, tmp_path, make_wav):
        """One song per folder with lyrics.txt + META.txt siblings (corpus layout)."""
        root = tmp_path / "dr"
        song_dir = root / "RAW" / "ivy lane" / "Glass Hearts-IZ0"
        make_wav(song_dir / "Kestrel, Ivy Lane - Glass Hearts (Lyrics)-IZ0.wav")
        (song_dir / "lyrics.txt").write_text("we could fix it", encoding="utf-8")
        (song_dir / "META.txt").write_text(
            "SONG:\nSINGER:ivy lane\nARTIST:kestrel\nGENRE:edm\nTYPE:\nQUALITY:\n",
            encoding="utf-8")

        _, new = scan_directory(root, subpath="RAW", language="en", gender="F",
                                singer="fallback-tag", source_quality="separated")
        rec = new[0]
        assert rec.meta.has_lyrics is True
        assert rec.meta.lyrics_path.endswith("lyrics.txt")
        assert rec.meta.singer == "ivy lane"  # META.txt beats the CLI tag
        assert rec.meta.song.startswith("Kestrel")  # empty SONG: falls back to stem
        assert rec.meta.source_quality == "separated"
        assert rec.meta.genre == "edm"
        assert rec.meta.domain == "sung"  # default until DOMAIN: is tagged
        assert rec.meta.processing is None  # untagged, not guessed

    def test_retag_updates_new_fields_only(self, tmp_path, make_wav):
        """retag picks up PROCESSING/DOMAIN/GENRE from META.txt but must never
        clobber the hand-repaired singer field by default."""
        root = tmp_path / "dr"
        song = root / "RAW" / "x" / "s1"
        make_wav(song / "take.wav")
        meta = song / "META.txt"
        meta.write_text("SINGER:june larke\nGENRE:pop\n", encoding="utf-8")
        manifest, _ = scan_directory(root, subpath="RAW")
        rec = manifest.records[0]
        rec.meta.singer = "june lark"  # the hand-fix
        manifest.upsert(rec)
        manifest.save()

        # user tags the song later (and fixes nothing else)
        meta.write_text("SINGER:june larke\nGENRE:Pop\nPROCESSING:heavy\n"
                        "DOMAIN:sung\n", encoding="utf-8")
        from signalml.manifest import retag_from_sidecars
        m2, changes, warnings = retag_from_sidecars(root)
        m2.save()

        rec2 = Manifest.for_data_root(root).records[0]
        assert rec2.meta.processing == "heavy"
        assert rec2.meta.genre == "pop"
        assert rec2.meta.singer == "june lark"  # NOT clobbered back to the typo
        assert ("processing" in {c[1] for c in changes})
        assert warnings == []

    def test_retag_maps_quality_letters(self, tmp_path, make_wav):
        """Logan's letter grades: QUALITY:A -> dry, B -> produced, C+ -> heavy."""
        root = tmp_path / "dr"
        for i, grade in enumerate(["A", "c"]):
            d = root / "RAW" / "x" / f"s{i}"
            make_wav(d / "take.wav", hz=220.0 + i * 30)
            (d / "META.txt").write_text(f"QUALITY:{grade}\n", encoding="utf-8")
        manifest, _ = scan_directory(root, subpath="RAW")
        assert [r.meta.processing for r in manifest.records] == ["dry", "heavy"]
        manifest.save()

        # explicit PROCESSING beats the letter grade on retag
        (root / "RAW" / "x" / "s0" / "META.txt").write_text(
            "QUALITY:A\nPROCESSING:produced\n", encoding="utf-8")
        from signalml.manifest import retag_from_sidecars
        _, changes, warnings = retag_from_sidecars(root)
        assert ("sng_0001", "processing", "dry", "produced") in changes
        assert warnings == []

    def test_retag_warns_on_bad_tag_value(self, tmp_path, make_wav):
        root = tmp_path / "dr"
        song = root / "RAW" / "x" / "s1"
        make_wav(song / "take.wav")
        (song / "META.txt").write_text("PROCESSING:autotuned\n", encoding="utf-8")
        manifest, _ = scan_directory(root, subpath="RAW")
        manifest.save()
        from signalml.manifest import retag_from_sidecars
        _, changes, warnings = retag_from_sidecars(root)
        assert changes == []
        assert warnings and "autotuned" in warnings[0][1]

    def test_commit_survives_concurrent_stage_snapshots(self, tmp_path, make_wav):
        """Two stages holding independent manifest snapshots (parallel align +
        features, the 2026-07-12 race) must not clobber each other's songs."""
        root = tmp_path / "dr"
        make_wav(root / "raw" / "a.wav")
        make_wav(root / "raw" / "b.wav", hz=330)
        manifest, _ = scan_directory(root)
        manifest.save()

        m1 = Manifest.for_data_root(root)  # "features" process
        m2 = Manifest.for_data_root(root)  # "align" process, stale snapshot
        r1 = m1.records[0]
        r1.status.featurized = True
        m1.commit(r1)
        r2 = m2.records[1]  # m2 never saw r1's update
        r2.status.aligned = True
        r2.quality.align_score = 0.9
        m2.commit(r2)

        final = Manifest.for_data_root(root)
        assert final.records[0].status.featurized is True  # not wiped by m2's commit
        assert final.records[1].status.aligned is True
        assert final.records[1].quality.align_score == 0.9

    def test_commit_same_song_merges_flags_and_quality(self, tmp_path, make_wav):
        """Same song touched by two parallel stages (align + features on sng_0050,
        2026-07-12): both flags and the score must survive, whoever commits last."""
        root = tmp_path / "dr"
        make_wav(root / "raw" / "a.wav")
        manifest, _ = scan_directory(root)
        manifest.save()

        m1 = Manifest.for_data_root(root)  # "align" process
        m2 = Manifest.for_data_root(root)  # "features" process, stale snapshot
        r1 = m1.records[0]
        r1.status.aligned = True
        r1.quality.align_score = 0.95
        m1.commit(r1)
        r2 = m2.records[0]  # same song; m2 never saw the align update
        r2.status.featurized = True
        m2.commit(r2)

        rec = Manifest.for_data_root(root).records[0]
        assert rec.status.aligned is True  # OR-merged, not clobbered
        assert rec.status.featurized is True
        assert rec.quality.align_score == 0.95  # non-None preserved

    def test_import_stems_marks_separated_and_dedupes(self, tmp_path, make_wav):
        """Pre-separated folders import without Demucs; yt-id duplicates of existing
        records are skipped (the existing separation wins over legacy stems)."""
        from signalml.manifest import import_stem_folders

        root = tmp_path / "dr"
        # existing record: a full-mix record whose folder carries a yt id
        make_wav(root / "raw" / "old" / "Song A (Cover)-AAAAAAAAAAA" / "mix.wav")
        manifest, _ = scan_directory(root)
        manifest.save()

        dup = root / "RAW" / "legacy_stems" / "Song A (Cover)-AAAAAAAAAAA"
        make_wav(dup / "vocals.wav", hz=300)
        fresh = root / "RAW" / "legacy_stems" / "Song B (Cover)-BBBBBBBBBBB"
        make_wav(fresh / "vocals.wav", hz=330)
        make_wav(fresh / "accompaniment.wav", hz=110)  # must NOT become a record
        (fresh / "lyrics.txt").write_text("la la", encoding="utf-8")
        (fresh / "META.txt").write_text("SINGER:Alice\nQUALITY:B\nGENRE:pop\n",
                                        encoding="utf-8")
        (root / "RAW" / "legacy_stems" / "empty-folder").mkdir()

        manifest, new, skipped = import_stem_folders(
            root, subpath="RAW/legacy_stems", language="en", gender="F")
        manifest.save()

        assert len(new) == 1
        rec = new[0]
        assert rec.status.separated is True
        assert rec.meta.singer == "alice"
        assert rec.meta.processing == "produced"  # QUALITY:B letter grade
        assert rec.meta.source_quality == "separated"
        assert rec.meta.song == "Song B (Cover)-BBBBBBBBBBB"  # folder-name fallback
        assert rec.meta.has_lyrics is True
        assert (root / "songs" / rec.id / "stems" / "vocals.wav").exists()
        analysis = json.loads(
            (root / "songs" / rec.id / "analysis.json").read_text(encoding="utf-8"))
        assert analysis["separate"]["model"] == "imported-legacy-stems"

        assert any("duplicate" in r for r in skipped.values())
        assert any("no vocals.wav" in r for r in skipped.values())
        # idempotent: nothing new on re-run
        _, new2, _ = import_stem_folders(root, subpath="RAW/legacy_stems")
        assert new2 == []

    def test_rescan_is_idempotent(self, tmp_path, make_wav):
        root = tmp_path / "dr"
        make_wav(root / "raw" / "song.wav")
        manifest, new = scan_directory(root)
        assert len(new) == 1
        manifest.save()

        manifest2, new2 = scan_directory(root)
        assert new2 == []
        assert len(manifest2) == 1

    def test_scan_tags_corpus_and_sidecar_wins(self, tmp_path, make_wav):
        root = tmp_path / "dr"
        make_wav(root / "RAW" / "a" / "take.wav")
        song = root / "RAW" / "b"
        make_wav(song / "take.wav", hz=333.0)
        (song / "META.txt").write_text("CORPUS:Session Tapes", encoding="utf-8")

        _, new = scan_directory(root, subpath="RAW", corpus="own")
        by_corpus = sorted(r.meta.corpus for r in new)
        # per-song META.txt beats the blanket flag; slugs are normalised
        assert by_corpus == ["own", "session-tapes"]

    def test_scan_missing_path_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            scan_directory(tmp_path / "nowhere")


def test_unknown_fields_survive_a_resave(tmp_path):
    """A field written by a newer checkout must survive load + save by an older one."""
    path = tmp_path / "manifest.jsonl"
    rec = json.loads(_record("sng_0001").model_dump_json())
    rec["meta"]["restricted"] = "tos-no-train"
    rec["status"]["future_stage"] = True
    rec["provenance"] = {"by": "newer branch"}
    path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    m = Manifest(path)
    m.add(_record("sng_0002", sha="def"))
    m.save()
    back = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert back[0]["meta"]["restricted"] == "tos-no-train"
    assert back[0]["status"]["future_stage"] is True
    assert back[0]["provenance"] == {"by": "newer branch"}
    assert "restricted" not in back[1]["meta"]
