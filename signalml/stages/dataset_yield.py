"""Where a song's singing goes on its way into a dataset (``signalml dataset yield``).

A dataset card says how many hours came out; it cannot say how many went in, or where
the rest went. Most of the loss happens in places the card never sees: the phrase
planner leaves singing the lyrics do not cover out of every utterance (a chorus repeat
the pasted text abbreviates is never aligned at all), the phrase gate drops whole
phrases, a clip holding one out-of-dictionary word (``spn``) is thrown away whole, and
fragments under ``min_clip_sec`` vanish. This report runs the same selection and
segmentation as ``dataset build`` (it calls them) without writing anything, and
assigns every voiced 10 ms of every song to exactly one bucket:

``kept``                      inside a training clip
``skipped: <reason>``         the whole song is out (recipe filter, missing stage output)
``outside phrases: edges``    before the first / after the last planned utterance
``outside phrases: gaps``     between utterances: singing the text does not cover
``gated: <reason>``           in a phrase the phrase gate removed
``clip: spn``                 in a clip dropped for an unknown-word phone
``clip: too short``           in a fragment under ``min_clip_sec``
``aligned as silence``        in the aligned stretch, but the aligner put no phone
                              there (a gap of ``split_gap_sec`` or more)

"Voiced" is the S4 silence map (``clean`` stats), the same measure ``align_score``
divides by; a song that was never cleaned counts its file duration instead. Read-only
and cheap: phones/utterances/quality JSON and wav headers, no audio samples.
"""

from __future__ import annotations

import csv
import fnmatch
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..manifest import Manifest, ManifestRecord
from .align_chunks import line_evidence
from .common import song_dir
from .dataset import (
    NO_CLIPS,
    BuildSummary,
    DatasetRecipe,
    SongCut,
    _drop_thin_singers,
    _select,
    cut_song,
)
from .lyrics import ASR_NAME
from .lyrics_check import norm_words
from .lyrics_resolve import human_lyrics_source, load_resolution, plain_lyrics

HOP = 0.01  # accounting resolution (s)

KEPT = "kept"
EDGES = "outside phrases: edges"
GAPS = "outside phrases: gaps"
SILENCE = "aligned as silence"
DROP_LABEL = {"spn": "clip: spn", "short": "clip: too short"}

_HEADER = re.compile(
    r"^\s*[\[(]?\s*(intro|outro|verse|pre-?chorus|chorus|post-?chorus|bridge|hook|"
    r"refrain|interlude|breakdown)\b[^\])]*[\])]?\s*:?\s*$", re.I)
_REPEAT = re.compile(r"(?:^|[\s(\[])(?:[x×]\s*\d+|\d+\s*[x×]|repeat\b)", re.I)


def repeat_markers(text: str) -> int:
    """Places pasted lyrics ask for a repeat instead of writing it out: ``(x2)``,
    ``Repeat chorus``, ``[Chorus x2]``, or a section header with no lines under it.
    Resolve drops those markers and adds no words, so the repeated singing has no text
    and the phrase planner leaves it unaligned."""
    lines = [ln.strip() for ln in text.splitlines()]
    body = [ln for ln in lines if ln]
    n = 0
    for i, ln in enumerate(body):
        if _REPEAT.search(ln):
            n += 1
        elif _HEADER.match(ln) and (i + 1 == len(body) or _HEADER.match(body[i + 1])):
            n += 1  # an empty section: "the chorus again here"
    return n


def _reason_key(reason: str) -> str:
    """A skip reason without its numbers and quoted values, for grouping."""
    key = re.sub(r"'[^']*'|\d+(?:\.\d+)?|None", "…", reason)
    return "skipped: " + re.split(r"\s+[(—]", key)[0].strip()


def _voiced_intervals(sdir: Path, rec: ManifestRecord) -> tuple[list[list[float]], bool]:
    """(voiced intervals in seconds, from the silence map?)."""
    try:
        data = json.loads((sdir / "analysis.json").read_text(encoding="utf-8"))
        return list(data["clean"]["stems"]["vocals"]["silence"]["intervals_sec"]), True
    except (OSError, KeyError, TypeError, ValueError):
        return [[0.0, float(rec.file.duration_sec or 0.0)]], False


def _mask(spans: Iterable[tuple[float, float]], n: int) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for s, e in spans:
        a, b = max(0, int(round(s / HOP))), min(n, int(round(e / HOP)))
        if b > a:
            m[a:b] = True
    return m


def _text_evidence(data_root: Path, rec: ManifestRecord, sdir: Path) -> dict:
    """Heard-but-not-in-the-text words and repeat markers - the two signs of lyrics
    that do not cover what is sung. Empty when the song has no Whisper words."""
    out: dict = {}
    if rec.meta.lyrics_path:
        try:
            src = human_lyrics_source(data_root / rec.meta.lyrics_path)
            out["repeat_markers"] = repeat_markers(
                src.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            pass
    asr = sdir / "lyrics" / ASR_NAME
    if not asr.exists() or not rec.meta.lyrics_path:
        return out
    try:
        segments = json.loads(asr.read_text(encoding="utf-8")).get("segments", [])
        resolution = load_resolution(sdir)
        text = resolution[0] if resolution else plain_lyrics(
            (data_root / rec.meta.lyrics_path).read_text(encoding="utf-8"))
        lines = [ln.strip() for ln in text.splitlines() if norm_words(ln)]
        ev = line_evidence(lines, segments)
        out["heard_words"] = sum(len(norm_words(w.get("w", "")))
                                 for seg in segments for w in (seg.get("words") or [])) \
            or sum(len(norm_words(seg.get("text", ""))) for seg in segments)
        out["heard_not_in_text"] = len(ev.extra)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return out


@dataclass
class SongYield:
    id: str
    group: str
    singer: str | None
    title: str | None
    voiced_sec: float
    from_silence_map: bool
    buckets: dict[str, float] = field(default_factory=dict)  # bucket -> seconds
    skip: str | None = None
    n_utterances: int | None = None
    longest_utterance_sec: float | None = None
    median_hnr_db: float | None = None
    spn_phones: int | None = None
    evidence: dict = field(default_factory=dict)

    @property
    def kept_sec(self) -> float:
        return self.buckets.get(KEPT, 0.0)

    @property
    def lost_sec(self) -> float:
        return self.voiced_sec - self.kept_sec

    @property
    def top_loss(self) -> tuple[str, float] | None:
        losses = [(k, v) for k, v in self.buckets.items() if k != KEPT and v > 0]
        return max(losses, key=lambda kv: kv[1]) if losses else None


def group_of(rec: ManifestRecord, by: str) -> str:
    if by == "singer":
        return rec.meta.singer or "(no singer)"
    if by == "corpus":
        return rec.meta.corpus or "(untagged)"
    parts = Path(rec.file.path).parts
    if len(parts) >= 2 and parts[0] == "RAW":
        return parts[1]  # RAW/<batch>/...
    return rec.meta.corpus or (parts[0] if parts else "?")


def _account(rec: ManifestRecord, data_root: Path, skip: str | None,
             song: SongCut | None, by: str, evidence: bool) -> SongYield:
    """``skip``: why the song is out before (or regardless of) its cut; ``song``: its
    cut, when it got that far."""
    sdir = song_dir(data_root, rec.id)
    intervals, from_map = _voiced_intervals(sdir, rec)
    end = max([e for _, e in intervals] + [float(rec.file.duration_sec or 0.0)])
    n = int(np.ceil(end / HOP)) + 1
    voiced = _mask(intervals, n)
    y = SongYield(id=rec.id, group=group_of(rec, by), singer=rec.meta.singer,
                  title=rec.meta.song, voiced_sec=round(float(voiced.sum()) * HOP, 2),
                  from_silence_map=from_map, skip=skip)
    if evidence:
        y.evidence = _text_evidence(data_root, rec, sdir)

    if song is not None:
        y.spn_phones = sum(1 for p in song.phones if p.get("noise"))
        if song.utterances:
            y.n_utterances = len(song.utterances)
            y.longest_utterance_sec = round(max(u["end"] - u["start"]
                                                for u in song.utterances), 2)
            hnr = [u["hnr_db"] for u in song.utterances if u.get("hnr_db") is not None]
            y.median_hnr_db = round(float(np.median(hnr)), 1) if hnr else None
        if song.skip:
            y.skip = y.skip or song.skip
    # a song out for want of a file, or by a filter, loses all of it to that reason; one
    # whose every phrase or fragment was dropped is still split up - that says why
    if y.skip is not None and (song is None or song.skip not in (None, NO_CLIPS)
                               or skip is not None):
        y.buckets = {_reason_key(y.skip): y.voiced_sec}
        return y

    # one label per frame, most specific first: a frame in a clip is kept whatever
    # else it is in; otherwise its gate, its dropped fragment, or where the planner put it
    label = np.full(n, "", dtype=object)

    def claim(spans: Iterable[tuple[float, float]], name: str) -> None:
        m = _mask(spans, n) & (label == "")
        label[m] = name

    claim(((c.start, c.end) for c in song.clips), KEPT)
    for why, s, e in song.gated:
        claim([(s, e)], f"gated: {why}")
    for why, s, e in song.drops:
        claim([(s, e)], DROP_LABEL.get(why, f"clip: {why}"))
    if song.utterances:
        utts = sorted(song.utterances, key=lambda u: u["start"])
        claim([(0.0, utts[0]["start"]), (utts[-1]["end"], end + HOP)], EDGES)
        claim([(a["end"], b["start"]) for a, b in zip(utts, utts[1:])
               if b["start"] > a["end"]], GAPS)
    label[label == ""] = SILENCE
    names, counts = np.unique(label[voiced], return_counts=True)
    y.buckets = {str(k): round(float(c) * HOP, 2) for k, c in zip(names, counts)}
    return y


def dataset_yield(
    data_root: str | Path,
    *,
    recipe: DatasetRecipe,
    by: str = "batch",
    groups: list[str] | None = None,
    ids: list[str] | None = None,
    evidence: bool = True,
) -> list[SongYield]:
    """Per-song yield for every record ``recipe`` would consider - optionally only the
    ``groups`` (batch, singer or corpus names per ``by``; shell-style patterns such as
    ``*13*``, case ignored) or the ``ids``."""
    data_root = Path(data_root)
    manifest = Manifest.for_data_root(data_root)
    pats = [g.lower() for g in groups or []]
    records = [r for r in manifest.records
               if (not ids or r.id in ids)
               and (not pats or any(fnmatch.fnmatchcase(group_of(r, by).lower(), p)
                                    for p in pats))]
    summary = BuildSummary(out_dir=data_root / "datasets" / recipe.name)
    selected = {r.id for r in _select(SimpleNamespace(records=records), recipe, summary,
                                      data_root)}
    for r in records:  # an explicit recipe whitelist hides the rest from _select
        if r.id not in selected and r.id not in summary.skipped:
            summary.skipped[r.id] = "not in recipe ids whitelist"

    songs = {r.id: cut_song(r, recipe, data_root) for r in records if r.id in selected}
    # the thin-singer floor needs every surviving song's clip time first, as in build
    cut_ok = [r for r in records if r.id in songs and not songs[r.id].skip]
    thin = BuildSummary(out_dir=summary.out_dir)
    _drop_thin_singers(cut_ok, {r.id: (songs[r.id].clips, songs[r.id].dropped)
                                for r in cut_ok}, recipe, thin)
    return [_account(r, data_root, summary.skipped.get(r.id) or thin.skipped.get(r.id),
                     songs.get(r.id), by, evidence) for r in records]


# ------------------------------------------------------------------------- report

def _h(sec: float) -> str:
    return f"{sec / 3600:6.2f} h  " if sec >= 3600 else f"{sec / 60:6.1f} min"


def _pct(part: float, whole: float) -> str:
    return f"{100 * part / whole:5.1f}%" if whole > 0 else "    -"


def totals(songs: list[SongYield]) -> dict[str, float]:
    out: dict[str, float] = {}
    for s in songs:
        for k, v in s.buckets.items():
            out[k] = out.get(k, 0.0) + v
    return out


def format_report(songs: list[SongYield], *, by: str = "batch", worst: int = 15) -> str:
    if not songs:
        return "dataset yield: no records match"
    voiced = sum(s.voiced_sec for s in songs)
    tot = totals(songs)
    lines = [f"dataset yield: {len(songs)} song(s), {_h(voiced).strip()} voiced "
             f"(S4 silence map), {_h(tot.get(KEPT, 0.0)).strip()} kept "
             f"({_pct(tot.get(KEPT, 0.0), voiced).strip()})", "",
             "where the voiced time went:"]
    for k, v in sorted(tot.items(), key=lambda kv: (kv[0] != KEPT, -kv[1])):
        lines.append(f"  {_h(v)}  {_pct(v, voiced)}  {k}")
    no_map = sum(1 for s in songs if not s.from_silence_map)
    if no_map:
        lines.append(f"  ({no_map} song(s) have no silence map yet: file duration used)")

    groups: dict[str, list[SongYield]] = {}
    for s in songs:
        groups.setdefault(s.group, []).append(s)
    if len(groups) > 1:
        lines += ["", f"by {by}:",
                  f"  {'':28} {'songs':>5} {'voiced':>10} {'kept':>10} {'kept%':>6}  "
                  f"biggest loss"]
        for g, ss in sorted(groups.items(), key=lambda kv: sum(s.kept_sec for s in kv[1])
                            / max(1e-9, sum(s.voiced_sec for s in kv[1]))):
            gv, gk = sum(s.voiced_sec for s in ss), sum(s.kept_sec for s in ss)
            gt = totals(ss)
            top = max(((k, v) for k, v in gt.items() if k != KEPT), key=lambda kv: kv[1],
                      default=None)
            lines.append(f"  {g[:28]:28} {len(ss):5d} {_h(gv)} {_h(gk)} {_pct(gk, gv)}  "
                         + (f"{top[0]} ({_pct(top[1], gv).strip()})" if top else "-"))

    ranked = sorted((s for s in songs if s.lost_sec > 0), key=lambda s: -s.lost_sec)
    if ranked and worst:
        lines += ["", f"songs losing the most (top {min(worst, len(ranked))}):"]
        for s in ranked[:worst]:
            top = s.top_loss
            notes = []
            if s.n_utterances is not None:
                notes.append(f"{s.n_utterances} utt, longest {s.longest_utterance_sec:.0f}s")
            if s.median_hnr_db is not None:
                notes.append(f"HNR {s.median_hnr_db:.1f}")
            if s.spn_phones:
                notes.append(f"{s.spn_phones} spn")
            ev = s.evidence
            if ev.get("heard_not_in_text"):
                notes.append(f"{ev['heard_not_in_text']}/{ev.get('heard_words', '?')} heard "
                             f"words not in text")
            if ev.get("repeat_markers"):
                notes.append(f"{ev['repeat_markers']} repeat marker(s) in lyrics")
            kept = f"{s.kept_sec:.0f}/{s.voiced_sec:.0f} s"
            lines.append(f"  {s.id}  {s.group[:16]:16} kept {kept:>11}  "
                         + (f"{top[0]} {top[1]:.0f}s" if top else "")
                         + (f"  [{'; '.join(notes)}]" if notes else ""))
            if s.title:
                lines.append(f"      {s.title[:90]}")
    return "\n".join(lines)


def write_csv(songs: list[SongYield], path: str | Path) -> Path:
    path = Path(path)
    buckets = sorted({k for s in songs for k in s.buckets}, key=lambda k: (k != KEPT, k))
    ev_keys = ("repeat_markers", "heard_words", "heard_not_in_text")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "group", "singer", "title", "voiced_sec", "kept_sec", "kept_frac",
                    "skip", "n_utterances", "longest_utterance_sec", "median_hnr_db",
                    "spn_phones", *ev_keys, *buckets])
        for s in songs:
            w.writerow([s.id, s.group, s.singer or "", s.title or "", s.voiced_sec,
                        round(s.kept_sec, 2),
                        round(s.kept_sec / s.voiced_sec, 3) if s.voiced_sec else "",
                        s.skip or "", s.n_utterances if s.n_utterances is not None else "",
                        s.longest_utterance_sec or "", s.median_hnr_db or "",
                        s.spn_phones if s.spn_phones is not None else "",
                        *[s.evidence.get(k, "") for k in ev_keys],
                        *[s.buckets.get(b, 0.0) for b in buckets]])
    return path
