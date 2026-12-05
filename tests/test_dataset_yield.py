"""`dataset yield` contract tests - offline. Every voiced 10 ms lands in exactly one
bucket, and the clips it counts are the clips `dataset build` writes."""

from __future__ import annotations

import json

import pytest

from signalml.manifest import Manifest, scan_directory
from signalml.stages.common import song_dir, update_analysis
from signalml.stages.dataset import DatasetRecipe, SegmentationCfg, build
from signalml.stages.dataset_yield import (
    EDGES,
    GAPS,
    KEPT,
    SILENCE,
    dataset_yield,
    format_report,
    repeat_markers,
    write_csv,
)

SEG = SegmentationCfg(split_gap_sec=0.4, min_clip_sec=1.0, max_clip_sec=15.0,
                      pad_sec=0.15, inner_sp_min_sec=0.05)


def _run(t0: float, t1: float, word: str, noise_at: int | None = None) -> list[dict]:
    n = round((t1 - t0) / 0.2)
    return [{"ph": "a", "start": round(t0 + 0.2 * i, 3), "end": round(t0 + 0.2 * (i + 1), 3),
             "word": f"{word}{i}", "stress": None, **({"noise": True} if i == noise_at else {})}
            for i in range(n)]


# U0 2-6 s healthy | U1 6-9 s collapsed | 9-11 s left out (excised) | U2 11-16 s:
# a clip with an spn phone, a 0.3 s fragment, then a good clip. Voiced 0.5-19.5 s.
PHONES = (_run(2.2, 5.8, "u") + _run(6.2, 8.8, "bad") + _run(11.2, 13.2, "spn", noise_at=3)
          + [{"ph": "a", "start": 13.7, "end": 14.0, "word": "frag", "stress": None}]
          + _run(14.6, 15.8, "ok"))
HEALTHY = {"floor_frac": 0.0, "max_floor_run": 0, "max_phone_sec": 0.2,
           "unsure_lyrics": False}
UTTS = [
    {"start": 2.0, "end": 6.0, "n_phones": 18, **HEALTHY},
    {"start": 6.0, "end": 9.0, "n_phones": 13, **HEALTHY, "floor_frac": 0.95},
    {"start": 11.0, "end": 16.0, "n_phones": 17, **HEALTHY},
]


def recipe(**overrides) -> DatasetRecipe:
    base = {"name": "y", "profile": "dev", "segmentation": SEG.model_dump(),
            "alignment_variant": "phrase", "phrase_gate": {"enabled": True},
            "filters": {"min_align_score": 0.5, "gender": None}}
    base.update(overrides)
    return DatasetRecipe.model_validate(base)


def _song(root, make_wav, *, singer="hanna", batch="data_13", hz=300.0):
    make_wav(root / "RAW" / batch / singer / f"{singer}.wav", seconds=1.0, hz=hz)
    manifest, (rec,) = scan_directory(root, subpath=f"RAW/{batch}", language="en",
                                      gender="F", singer=singer)
    rec.status.separated = rec.status.cleaned = rec.status.aligned = True
    rec.quality.align_score = 0.9
    manifest.upsert(rec)
    manifest.save()
    sdir = song_dir(root, rec.id)
    make_wav(sdir / "clean" / "vocals.wav", seconds=20.0)
    update_analysis(sdir, "clean", {"profile": "dev", "stems": {"vocals": {"silence": {
        "intervals_sec": [[0.5, 19.5]], "voiced_sec": 19.0}}}})
    (sdir / "align").mkdir(parents=True, exist_ok=True)
    (sdir / "align" / "phones.json").write_text(json.dumps({"phones": PHONES}),
                                                encoding="utf-8")
    (sdir / "align" / "utterances.json").write_text(json.dumps(UTTS), encoding="utf-8")
    update_analysis(sdir, "align", {"mode": "phrases", "align_score": 0.9})
    return rec.id


def test_every_voiced_frame_lands_in_one_bucket(tmp_path, make_wav):
    root = tmp_path / "dr"
    sid = _song(root, make_wav)
    (song,) = dataset_yield(root, recipe=recipe())
    assert song.id == sid and song.group == "data_13" and song.skip is None
    b = song.buckets
    assert sum(b.values()) == pytest.approx(song.voiced_sec, abs=0.02)
    assert song.voiced_sec == pytest.approx(19.0)
    expect = {KEPT: 3.9 + 1.5, "gated: floor_frac": 3.0, GAPS: 2.0, "clip: spn": 2.0,
              "clip: too short": 0.3, EDGES: 1.5 + 3.5, SILENCE: 1.3}
    assert set(b) == set(expect)
    for k, v in expect.items():
        assert b[k] == pytest.approx(v, abs=0.03), k
    assert song.n_utterances == 3 and song.longest_utterance_sec == 5.0
    assert song.spn_phones == 1


def test_clips_match_what_build_writes(tmp_path, make_wav):
    root = tmp_path / "dr"
    _song(root, make_wav)
    (song,) = dataset_yield(root, recipe=recipe())
    s = build(root, recipe=recipe())
    assert s.clips == 2 and s.dropped_clips == 2 and s.gated_phrases == {"floor_frac": 1}
    assert s.seconds == pytest.approx(song.kept_sec, abs=0.03)  # all clip audio is voiced


def test_a_song_left_out_loses_everything_to_its_reason(tmp_path, make_wav):
    root = tmp_path / "dr"
    sid = _song(root, make_wav)
    m = Manifest.for_data_root(root)
    rec = m.get(sid)
    rec.meta.singer = None
    m.upsert(rec)
    m.save()
    (song,) = dataset_yield(root, recipe=recipe())
    assert song.buckets == {"skipped: singer is null": 19.0}
    # a missing stage output is a reason too: the HNR gate without a quality file
    rec.meta.singer, rec.meta.source_quality = "hanna", "separated"
    m.upsert(rec)
    m.save()
    (song,) = dataset_yield(root, recipe=recipe(phrase_gate={"enabled": True,
                                                             "min_hnr_db": 13.0}))
    assert "signalml quality" in song.skip
    assert list(song.buckets) == ["skipped: phrase_gate min_hnr_db on but no current "
                                  "quality.json"]


def test_a_song_with_nothing_left_is_still_split_up(tmp_path, make_wav):
    """Every phrase gated: build skips the song, the report says which gate did it."""
    root = tmp_path / "dr"
    sid = _song(root, make_wav)
    bad = [dict(u, floor_frac=0.95) for u in UTTS]
    (song_dir(root, sid) / "align" / "utterances.json").write_text(json.dumps(bad),
                                                                   encoding="utf-8")
    (song,) = dataset_yield(root, recipe=recipe())
    assert "no usable clips" in song.skip and song.kept_sec == 0
    assert song.buckets["gated: floor_frac"] == pytest.approx(12.0, abs=0.03)


def test_thin_singers_and_group_patterns(tmp_path, make_wav):
    root = tmp_path / "dr"
    _song(root, make_wav, singer="hanna", batch="new data_13")
    _song(root, make_wav, singer="other", batch="data_09", hz=410.0)
    songs = dataset_yield(root, recipe=recipe(), groups=["*13*"])
    assert [s.group for s in songs] == ["new data_13"]
    thin = recipe(filters={"min_align_score": 0.5, "gender": None,
                           "min_singer_minutes": 1.0})
    for s in dataset_yield(root, recipe=thin):
        assert list(s.buckets) == ["skipped: singer … has … min of clips across the "
                                   "build < min_singer_minutes …"]
    by_singer = dataset_yield(root, recipe=recipe(), by="singer", groups=["HANNA"])
    assert [s.singer for s in by_singer] == ["hanna"]


def test_repeat_markers():
    pasted = ("[Verse 1]\nmorning rain upon the river\n\n[Chorus]\nsing it louder now\n\n"
              "[Verse 2]\ncarry me across the water (x2)\n\n[Chorus]\n\nRepeat chorus\n"
              "[Bridge x2]\nhold on\n[Outro]")
    # (x2), [Chorus] + "Repeat chorus" (one repeat), [Bridge x2], the empty [Outro]
    assert repeat_markers(pasted) == 4
    assert repeat_markers("[Chorus]\nsing it\n[Chorus]\n[Verse 2]\nmore") == 1
    assert repeat_markers("morning rain\nupon the river\n") == 0


def test_heard_words_the_text_lacks(tmp_path, make_wav):
    """A chorus sung twice but written once: its second pass has no text."""
    root = tmp_path / "dr"
    sid = _song(root, make_wav)
    lines = ["morning rain upon the river", "carry me across the water",
             "sing it louder sing it now"]
    sung = lines + [lines[2]]
    words, t = [], 1.0
    for line in sung:
        for w in line.split():
            words.append({"w": w, "start": t, "end": t + 0.3})
            t += 0.4
        t += 1.0
    sdir = song_dir(root, sid)
    lyr = root / "RAW" / "data_13" / "hanna" / "lyrics.txt"
    lyr.write_text("\n".join(lines) + "\n", encoding="utf-8")
    lyr.with_name("lyrics.source.txt").write_text(
        "[Verse]\n" + "\n".join(lines[:2]) + "\n[Chorus]\n" + lines[2] + "\n[Chorus]\n",
        encoding="utf-8")
    (sdir / "lyrics").mkdir(parents=True, exist_ok=True)
    (sdir / "lyrics" / "asr.json").write_text(json.dumps({"segments": [
        {"start": 1.0, "end": t, "text": " ".join(sung), "words": words}]}),
        encoding="utf-8")
    m = Manifest.for_data_root(root)
    rec = m.get(sid)
    rec.meta.has_lyrics, rec.meta.lyrics_path = True, lyr.relative_to(root).as_posix()
    m.upsert(rec)
    m.save()
    (song,) = dataset_yield(root, recipe=recipe())
    assert song.evidence == {"repeat_markers": 1, "heard_words": 22,
                             "heard_not_in_text": 6}
    report = format_report([song])
    assert "6/22 heard words not in text" in report and "1 repeat marker" in report
    assert dataset_yield(root, recipe=recipe(), evidence=False)[0].evidence == {}


def test_report_and_csv(tmp_path, make_wav):
    root = tmp_path / "dr"
    _song(root, make_wav, singer="hanna", batch="data_13")
    _song(root, make_wav, singer="other", batch="data_09", hz=410.0)
    songs = dataset_yield(root, recipe=recipe())
    report = format_report(songs)
    assert "where the voiced time went:" in report and "by batch:" in report
    assert "data_13" in report and "gated: floor_frac" in report
    rows = write_csv(songs, tmp_path / "y.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 3 and rows[0].startswith("id,group,singer")
    assert format_report([]) == "dataset yield: no records match"
