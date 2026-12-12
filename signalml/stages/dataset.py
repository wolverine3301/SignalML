"""S6b dataset — manifest query -> vendored-trainer raw dataset + dataset card.

Contract: docs/PIPELINE_AND_CONTRACTS.md §S6b; integration target:
docs/notes/vendor_diffsinger.md (D2, adopt-their-world). A dataset is a *pure
function of the manifest + recipe*: filters select records, clips are cut at
aligned silence gaps (phones.json is the authority, so clips always start/end in
silence), and the output is exactly what the vendored binarizer consumes:

    datasets/<name>/<singer>-<lang>/wavs/*.wav + transcriptions.csv
    datasets/<name>/{dictionary.txt, config_acoustic.yaml, dataset_card.md}

Refusals are per-song and loud: null gender, below-threshold alignment, profile
mismatch (clips must come from the recipe's audio profile end-to-end, Q11).
``trainer: variance`` is blocked until D1 lands note labels (note_seq/note_dur).
Phoneme tokens are IPA straight from phones.json plus SP (silence) — the D3
smoke test passed on 2026-09-20: the vendored binarizer accepts all 87 IPA names,
so the ASCII-transliteration fallback stays unused. AP (breath) is a global token
we never emit, so the generated config merges it into SP (see
``_write_trainer_config``).
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import re
import shutil
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import soundfile as sf
import yaml
from pydantic import BaseModel, Field, field_validator

from ..config import CONFIGS_DIR, active_profile
from ..manifest import Manifest, ManifestRecord, _normalize_corpus
from .common import song_dir, variant_is_stale
from .dereverb import OUT_NAME as DEREVERB_WAV
from .dereverb import audio_is_current as dereverb_audio_is_current
from .dereverb import compose as compose_dereverb
from .dereverb import load_verdicts as load_dereverb_verdicts
from .phrase_quality import load_quality, quality_name

SP = "SP"  # silence token (DiffSinger global phoneme)
AP = "AP"  # aspiration token (reserved; we do not detect breaths yet)
PH_NUM_PHONE_SET = "mfa_ipa/en_v1"  # nucleus inventory for ph_num_mode: vowel_onset
UNTAGGED = "(untagged)"  # how a record with no corpus tag reads in recipes and cards


class DatasetFilters(BaseModel):
    domain: str = "sung"
    language: str = "en"
    gender: str | None = "F"
    # corpus scoping: [] = every corpus. `corpora` whitelists (one corpus, or a
    # combination); `exclude_corpora` blacklists (e.g. drop non-commercial sources
    # from a run that has to ship). Untagged records read as "(untagged)" - in both
    # lists, so `exclude_corpora: ["(untagged)"]` keeps unknown-source audio out.
    # Names are normalised like the manifest's corpus tags (case, spaces).
    corpora: list[str] = []
    exclude_corpora: list[str] = []
    min_align_score: float = 0.8
    # lyrics --resolve's agreement (share of the lyric words Whisper heard). Low means
    # the text and the singing part ways broadly - a cover that skipped a rap verse,
    # rewrote lines - where resolve's line-by-line repairs are least reliable. Phrase
    # coverage does not see it (2026-09-26: no song under 0.6 agreement was under 0.6
    # coverage). 0 = off; a song without a resolution fails any threshold above 0.
    min_lyrics_agreement: float = 0.0
    exclude_processing: list[str] = ["heavy"]
    singers: list[str] = []  # empty = all singers
    # Tags that are not one voice: a producer credited as the singer pools several
    # featured vocalists into one spk_id, which is worse than leaving them out.
    exclude_singers: list[str] = []
    # Songs whose lyrics came from ASR (meta.lyrics_source "asr:...", S5a). Measured
    # 2026-09-25: alignments from Whisper lyrics agree with hand-lyrics alignments on
    # only ~58% of sung time, and align_score cannot tell (it reads ~1.0 either way).
    # False keeps a run on human lyrics only; True admits machine-lyric songs.
    machine_lyrics: bool = True
    # Drop a speaker whole when its *clipped* audio falls under this (0 = keep all).
    # Measured after segmentation, never on manifest duration: raw vocals are ~44%
    # silence and sub-minimum fragments, so a singer who reads as 5 minutes in the
    # manifest can be under 3 in the dataset.
    min_singer_minutes: float = 0.0
    ids: list[str] = []  # optional explicit whitelist (intersected with filters)
    # explicit blacklist - for selections no manifest field expresses (e.g. which
    # backing parts of a multitrack session a run takes); keep it in a .local overlay
    exclude_ids: list[str] = []


class SegmentationCfg(BaseModel):
    split_gap_sec: float = 0.4  # a phone gap this long ends a clip
    min_clip_sec: float = 2.0
    max_clip_sec: float = 15.0
    pad_sec: float = 0.15  # silence kept around each clip
    inner_sp_min_sec: float = 0.05  # smaller gaps merge into the previous phone
    drop_noise_clips: bool = True  # clips containing spn (alignment holes)
    # How phones are grouped into the `ph_num` column. The variance model treats a group
    # as "the phones within each NOTE" (their binarizer's words, and at inference a new
    # group starts at every non-slur note), so dictionary words are the wrong unit for
    # anything multi-syllable. vowel_onset = a group starts at each vowel/syllabic
    # nucleus (and at SP/AP); consonants join the group before them, since a sung note
    # lands on its vowel and the onset consonant is sung ahead of the beat. `word` is
    # the original (2026-09-22) division, kept so existing datasets rebuild identically.
    ph_num_mode: Literal["word", "vowel_onset"] = "word"
    # Fold phoneme variants before they reach the trainer (score/phoneset.PHONE_MERGES).
    # consonant_core: dialect allophones of each consonant -> its base phoneme. The
    # same map must be applied to scores at inference (score to-ds --phone-merge).
    phone_merge: Literal["none", "consonant_core"] = "none"


# The mel/audio contract is owned end-to-end by the active audio profile (D5,
# docs/notes/vendor_diffsinger.md). These keys are written from the profile and may
# never be hand-set in a recipe: a dataset binarized at one sample rate and trained
# under another fails silently, which is the exact bug class CLAUDE.md names.
PROFILE_OWNED_KEYS = frozenset({
    "audio_sample_rate", "audio_num_mel_bins", "hop_size", "fft_size", "win_size",
    "fmin", "fmax", "mel_base", "dictionaries", "datasets", "binary_data_dir",
    "num_spk", "use_spk_id", "num_lang", "use_lang_id",
})


class TrainerOpts(BaseModel):
    """Machine-shaped knobs for the generated trainer config.

    Everything here is about *the box the run happens on*, not about the data — the
    defaults are sized for an 8 GB card (the 2080S work PC) so a laptop build is
    runnable, and the rig recipes raise them. ``extra`` is the escape hatch for any
    other vendored-trainer key, merged last, with the audio contract fenced off.
    """

    max_batch_frames: int = 30000   # their acoustic template: 50000
    max_batch_size: int = 16        # their acoustic template: 64
    binarization_workers: int = 4
    pe: str = "parselmouth"         # no checkpoint needed; rmvpe is a quality upgrade
    # Harmonic-noise separation. Their base.yaml ships 'vr', which loads an NN
    # checkpoint eagerly during binarization even when nothing consumes its output
    # — and we train no breathiness/voicing/tension embeds, so nothing does. 'world'
    # is their documented default, needs no checkpoint, and stays lazy. Switch to
    # 'vr' (with hnsep_ckpt) the day those embeds go on.
    hnsep: str = "world"
    hnsep_ckpt: str | None = None
    vocoder: str = "NsfHifiGAN"
    # community NC checkpoint = dev preview ONLY (Q4); own vocoder replaces it
    vocoder_ckpt: str =         "checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt"
    # None = auto: vocoder validation only at prod (no dev-profile vocoder exists)
    val_with_vocoder: bool | None = None
    max_updates: int | None = None      # None = their config's value
    val_check_interval: int | None = None
    # num_ckpt_keep is a ROLLING window: the last N checkpoints, nothing else. A run
    # whose validation loss bottoms early (overfit_v1 hit its best at step 3000 of
    # 20000 on 2026-09-20) deletes the good checkpoint long before it finishes. The
    # permanent_* pair is their answer - every Nth checkpoint from `start` is kept
    # regardless - and their defaults (80000/20000) only bite in runs far longer than
    # ours. Cost is disk: an acoustic checkpoint is ~850 MB.
    num_ckpt_keep: int | None = None
    permanent_ckpt_start: int | None = None
    permanent_ckpt_interval: int | None = None
    extra: dict[str, object] = {}

    @field_validator("extra")
    @classmethod
    def _no_profile_keys(cls, v: dict[str, object]) -> dict[str, object]:
        clash = sorted(set(v) & PROFILE_OWNED_KEYS)
        if clash:
            raise ValueError(
                f"trainer_opts.extra may not set {clash}: those come from the audio "
                f"profile and the manifest (D5 mel contract). Change the profile or "
                f"the recipe filters instead."
            )
        return v


class PhraseGate(BaseModel):
    """Leave badly aligned phrases out of the clips (needs a phrase alignment:
    ``align --phrases`` writes the per-phrase numbers to ``align/utterances*.json``).

    Stacking at MFA's 30 ms floor is common even in good phrases (41% of the pilot's
    have a run of 4+ floor phones), so only near-total collapse counts. Measured on
    the corpus (2026-09-26): 0.7 / 8 / 5 s removes 18% of phrases and 34% of clip
    hours - a removed phrase also strands neighbouring fragments below min_clip_sec -
    while these defaults remove the worst 3.5% of phrases and 13% of hours, much of
    it single phones stretched over seconds. The phrase's phones are removed and clips
    never extend into its audio. None disables a test."""

    enabled: bool = False
    max_floor_frac: float | None = 0.9   # share of the phrase's phones at the floor
    max_floor_run: int | None = 16       # consecutive floor phones
    max_phone_sec: float | None = 10.0   # one phone held longer than this
    # A line lyrics --resolve could not vouch for. Off by default: on hand-corrected
    # lyrics 4-7% of lines come out unsure, nearly all Whisper missing a sung line
    # (2026-09-26), so this mostly throws good phrases away.
    drop_unsure_lyrics: bool = False
    # Audio quality (needs `signalml quality`, which writes align/quality*.json beside
    # the utterances): a phrase whose median HNR is under this is left out - bleed,
    # separation warble, stacked voices. A blind listening calibration (2026-10-08)
    # put it at 13 dB. Judged per phrase on purpose: separated songs often hold clean
    # and damaged stretches side by side. Applies only to records whose
    # `source_quality` is in `quality_scope`; a song in scope without a current quality
    # file is skipped rather than let through ungated.
    min_hnr_db: float | None = None
    quality_scope: list[str] = ["separated"]


def phrase_fails(u: dict, gate: PhraseGate) -> str | None:
    if u.get("n_phones", 0) == 0:
        return None  # nothing aligned there: no phones to drop
    if gate.drop_unsure_lyrics and u.get("unsure_lyrics"):
        return "unsure_lyrics"
    if gate.max_floor_frac is not None and (u.get("floor_frac") or 0) >= gate.max_floor_frac:
        return "floor_frac"
    if gate.max_floor_run is not None and u.get("max_floor_run", 0) >= gate.max_floor_run:
        return "floor_run"
    if gate.max_phone_sec is not None and (u.get("max_phone_sec") or 0) > gate.max_phone_sec:
        return "long_phone"
    if (gate.min_hnr_db is not None and u.get("hnr_db") is not None
            and u["hnr_db"] < gate.min_hnr_db):
        return "low_hnr"
    return None


class DereverbUse(BaseModel):
    """Use ``signalml dereverb`` output: kept phrases come from clean/vocals.dereverb.wav.

    Only records whose ``source_quality`` is in ``scope`` and that have current verdicts
    (``align/dereverb*.json`` for the alignment this build reads) are composed; others
    use the original audio and are counted in the card. The phrase gate's HNR test
    reads the de-reverbed HNR for kept phrases, so wet-but-clean singing can pass it."""

    enabled: bool = False
    scope: list[str] = ["separated"]


class DatasetRecipe(BaseModel):
    name: str
    trainer: Literal["acoustic", "variance"] = "acoustic"
    profile: str = "prod"  # clips must come from clean/ at this profile (Q11)
    filters: DatasetFilters = Field(default_factory=DatasetFilters)
    segmentation: SegmentationCfg = Field(default_factory=SegmentationCfg)
    # Read align/phones.<variant>.json (an `align --variant` output) instead of
    # align/phones.json; songs without that file are skipped - unless their main
    # alignment was itself made that way (`phrase`: `align --phrases` as the first
    # alignment records mode "phrases" - the multitrack imports).
    alignment_variant: str | None = None
    phrase_gate: PhraseGate = Field(default_factory=PhraseGate)
    dereverb: DereverbUse = Field(default_factory=DereverbUse)
    test_clips_per_speaker: int = 2
    trainer_opts: TrainerOpts = Field(default_factory=TrainerOpts)


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, val in over.items():
        nested = isinstance(val, dict) and isinstance(out.get(key), dict)
        out[key] = _deep_merge(out[key], val) if nested else val
    return out


def local_overlay_path(path: str | Path) -> Path:
    """``dataset.x.yaml`` -> ``dataset.x.local.yaml`` beside it (gitignored)."""
    path = Path(path)
    return path.with_name(f"{path.stem}.local{path.suffix}")


def load_dataset_recipe(path: str | Path | None = None, *, local: bool = True) -> DatasetRecipe:
    """Load a recipe, deep-merging its gitignored ``.local.yaml`` overlay when present.

    Anything that names the private corpus - which singers a run uses or excludes -
    lives in the overlay, never in the tracked recipe (the repo is public). Dicts merge
    key by key; lists and scalars in the overlay replace the base value."""
    path = Path(path) if path else CONFIGS_DIR / "dataset.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    overlay = local_overlay_path(path)
    if local and overlay.exists():
        data = _deep_merge(data, yaml.safe_load(overlay.read_text(encoding="utf-8")) or {})
    return DatasetRecipe.model_validate(data)


@dataclass
class BuildSummary:
    out_dir: Path
    clips: int = 0
    seconds: float = 0.0
    songs_used: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)  # id -> reason
    dropped_clips: int = 0  # noise/too-short/unsplittable
    gated_phrases: dict[str, int] = field(default_factory=dict)  # reason -> count
    gated_sec: float = 0.0
    dereverb_songs: int = 0      # songs composed from de-reverbed phrases
    dereverb_phrases: int = 0    # phrases taken from the de-reverbed audio
    dereverb_missing: int = 0    # in scope but no current verdicts, or the de-reverbed
    #                              audio is stale (re-cleaned since): original audio used


@dataclass(frozen=True)
class Clip:
    start: float  # in-song seconds, pad included
    end: float
    tokens: tuple[str, ...]
    durations: tuple[float, ...]
    has_noise: bool
    # phones per word, in token order and summing to len(tokens) - the trainer's
    # `ph_num` column (word division). Required for variance duration prediction and
    # by SOME's dataset mode; see docs/notes/note_transcription.md.
    ph_num: tuple[int, ...] = ()


def vowel_onset_groups(tokens: tuple[str, ...] | list[str],
                       is_nucleus: Callable[[str], bool]) -> tuple[int, ...]:
    """``ph_num`` with one group per note onset: SP/AP and every nucleus open a group,
    consonants extend the open one (a leading consonant with nothing open opens one)."""
    groups: list[int] = []
    for tok in tokens:
        if tok in (SP, AP) or is_nucleus(tok) or not groups:
            groups.append(1)
        else:
            groups[-1] += 1
    return tuple(groups)


def segment_phones(
    phones: list[dict], cfg: SegmentationCfg, *, audio_len_sec: float,
    blocked: list[tuple[float, float]] | None = None,
) -> tuple[list[Clip], int]:
    """Cut aligned phones into training clips at silence gaps.

    Greedy: a gap >= split_gap_sec always splits; exceeding max_clip_sec splits at
    the widest inner gap (>= inner_sp_min_sec) of the open run, repeatedly until it
    fits, or force-splits at the current phone boundary when the run has no usable gap
    at all. Returns (clips, dropped_count) where dropped covers too-short and
    (optionally) noise-containing clips.

    ``blocked``: audio intervals no clip may reach into (gated phrases, whose phones
    the caller has already removed) - a clip always ends before one, and its padding
    stops at the edge, so that audio is never labelled as silence.
    """
    blocked = sorted(blocked or [])

    def crosses_block(t0: float, t1: float) -> bool:
        return any(bs < t1 and be > t0 for bs, be in blocked)

    def pad_bounds(t0: float, t1: float) -> tuple[float, float]:
        lo = max([be for _, be in blocked if be <= t0 + 1e-9], default=0.0)
        hi = min([bs for bs, _ in blocked if bs >= t1 - 1e-9], default=audio_len_sec)
        return lo, hi
    from ..score.phoneset import PHONE_MERGES

    merge = PHONE_MERGES[cfg.phone_merge]
    clips: list[Clip] = []
    dropped = 0
    group: list[dict] = []

    def flush(g: list[dict]) -> None:
        nonlocal dropped
        if not g:
            return
        span = g[-1]["end"] - g[0]["start"]
        has_noise = any(p.get("noise") for p in g)
        if span < cfg.min_clip_sec or (cfg.drop_noise_clips and has_noise):
            dropped += 1
            return
        lo, hi = pad_bounds(g[0]["start"], g[-1]["end"])
        start = max(0.0, lo, g[0]["start"] - cfg.pad_sec)
        end = min(audio_len_sec, hi, g[-1]["end"] + cfg.pad_sec)
        tokens: list[str] = []
        durations: list[float] = []
        # ph_num counts phones per word. SP is its own word, and a word ends when the
        # word label changes or a silence token separates two phones. Adjacent
        # identical labels with no gap ("na na") merge into one group: phones.json
        # carries a word *string*, not a word index, so that is the honest limit -
        # the sum still matches ph_seq, only the division is coarser there.
        groups: list[int] = []

        def open_word(count: int = 1) -> None:
            groups.append(count)

        def extend_word() -> None:
            groups[-1] += 1

        prev_word: object = object()  # sentinel: nothing has been emitted yet
        cursor = start
        for p in g:
            gap = p["start"] - cursor
            if gap >= cfg.inner_sp_min_sec:
                tokens.append(SP)
                durations.append(gap)
                open_word()
                prev_word = None  # a silence always closes the previous word
                cursor = p["start"]
            ph_end = max(p["end"], cursor)  # tiny gaps merge into this phone
            tokens.append(merge.get(p["ph"], p["ph"]))
            durations.append(ph_end - cursor)
            word = p.get("word")
            if word is not None and word == prev_word:
                extend_word()
            else:
                open_word()
            prev_word = word
            cursor = ph_end
        if end - cursor >= 1e-4:
            tokens.append(SP)
            durations.append(end - cursor)
            open_word()
        if cfg.ph_num_mode == "vowel_onset":
            from ..score.phoneset import get_phone_set
            groups = list(vowel_onset_groups(tokens, get_phone_set(PH_NUM_PHONE_SET).is_nucleus))
        clips.append(Clip(start=start, end=end, tokens=tuple(tokens),
                          durations=tuple(durations), has_noise=has_noise,
                          ph_num=tuple(groups)))

    def best_gap_in(g: list[dict]) -> int | None:
        """Index in ``g`` of the phone AFTER the widest usable inner gap (first wins)."""
        best_idx, best = None, 0.0
        for i in range(1, len(g)):
            gap = g[i]["start"] - g[i - 1]["end"]
            if gap >= cfg.inner_sp_min_sec and gap > best:
                best_idx, best = i, gap
        return best_idx

    for p in phones:
        if not group:
            group = [p]
            continue
        gap = p["start"] - group[-1]["end"]
        if gap >= cfg.split_gap_sec or (blocked and crosses_block(group[-1]["end"],
                                                                  p["start"])):
            flush(group)
            group = [p]
            continue
        group.append(p)
        # Over length: split at the widest gap of what is open now. The remainder is
        # searched afresh each time, so a gap that lost to a wider one earlier is
        # still there for the next split - forgetting it forced splits mid-phrase,
        # whose padding labels sung audio as SP.
        while len(group) > 1 and group[-1]["end"] - group[0]["start"] > cfg.max_clip_sec:
            idx = best_gap_in(group)
            if idx is None:  # no usable gap: force split before the newest phone
                idx = len(group) - 1
            flush(group[:idx])
            group = group[idx:]
    flush(group)
    return clips, dropped


def _sanitize(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "unknown"


def speaker_names(singers: list[str]) -> dict[str, str]:
    """singer -> the speaker name its folder and trainer entry use.

    Usually just ``_sanitize(singer)``. Distinct singers that sanitize alike ("anna b"
    and "anna-b"; two names with no ASCII letters, which both read "unknown") would
    otherwise share one folder and one spk_id - a blended timbre the voice bank then
    measures novelty against - so each colliding name gets a short hash of the raw name.
    Names that do not collide are left alone, so existing datasets rebuild identically.
    """
    base = {s: _sanitize(s) for s in singers}
    taken = Counter(base.values())
    return {s: (f"{name}_{hashlib.sha256(s.encode('utf-8')).hexdigest()[:6]}"
                if taken[name] > 1 else name)
            for s, name in base.items()}


def _profile_of(sdir: Path) -> str | None:
    analysis = sdir / "analysis.json"
    if not analysis.exists():
        return None
    try:
        return json.loads(analysis.read_text(encoding="utf-8"))["clean"]["profile"]
    except (KeyError, json.JSONDecodeError, OSError):
        return None


# main-alignment ``mode`` that stands in for a missing variant of the same kind
_VARIANT_MODES = {"phrase": "phrases"}


def _analysis(data_root: Path, song_id: str) -> dict:
    try:
        return json.loads((song_dir(data_root, song_id) / "analysis.json")
                          .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _variant_suffix(data_root: Path, rec: ManifestRecord, variant: str) -> str | None:
    """File suffix of a song's ``variant`` alignment: ``.<variant>`` for an ``align
    --variant`` output, ``""`` when the main alignment was itself made that way, None
    when the song has neither.

    Neither counts once it is out of date: a variant flagged stale (its audio or lyrics
    changed since, ``common.mark_variants_stale``), or a main alignment whose manifest
    ``aligned`` flag was reset for the same reason - the files stay on disk either way.
    """
    sdir = song_dir(data_root, rec.id)
    analysis = _analysis(data_root, rec.id)
    if (sdir / "align" / f"phones.{variant}.json").exists() \
            and not variant_is_stale(analysis, variant):
        return f".{variant}"
    mode = _VARIANT_MODES.get(variant)
    if mode and rec.status.aligned and (sdir / "align" / "phones.json").exists() \
            and (analysis.get("align") or {}).get("mode") == mode:
        return ""
    return None


def _variant_score(data_root: Path, rec: ManifestRecord, variant: str) -> float | None:
    """align_score of the song's ``variant`` alignment (an ``align --variant`` output
    keeps it in analysis.json, since a variant never touches the manifest), or None when
    the song has no current alignment of that kind."""
    suffix = _variant_suffix(data_root, rec, variant)
    if suffix is None:
        return None
    try:
        return float(_analysis(data_root, rec.id)[f"align{suffix}"]["align_score"])
    except (KeyError, TypeError, ValueError):
        return None


def _lyrics_agreement(data_root: Path, song_id: str) -> float | None:
    try:
        data = json.loads((song_dir(data_root, song_id) / "analysis.json")
                          .read_text(encoding="utf-8"))
        return float(data["lyrics_resolve"]["agreement"])
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _select(manifest: Manifest, recipe: DatasetRecipe, summary: BuildSummary,
            data_root: Path) -> list[ManifestRecord]:
    f = recipe.filters
    # the name the card and `manifest report` print for an untagged record, so a recipe
    # can scope on exactly what they show
    wanted_corpora = {_normalize_corpus(c) or UNTAGGED for c in f.corpora}
    excluded_corpora = {_normalize_corpus(c) or UNTAGGED for c in f.exclude_corpora}
    selected: list[ManifestRecord] = []
    for rec in manifest.records:
        reason = None
        corpus = rec.meta.corpus or UNTAGGED
        if f.ids and rec.id not in f.ids:
            continue  # not even reported: an explicit whitelist is self-documenting
        if rec.meta.excluded:
            reason = f"excluded by review: {rec.meta.excluded}"
        elif rec.id in f.exclude_ids:
            reason = "excluded by recipe id list"
        elif rec.meta.domain != f.domain:
            reason = f"domain {rec.meta.domain!r} != {f.domain!r}"
        elif rec.meta.language != f.language:
            reason = f"language {rec.meta.language!r} != {f.language!r}"
        elif f.gender and rec.meta.gender != f.gender:
            reason = "gender is null (tag it)" if rec.meta.gender is None else \
                f"gender {rec.meta.gender!r} != {f.gender!r}"
        elif wanted_corpora and corpus not in wanted_corpora:
            reason = f"corpus {corpus!r} not in recipe corpora {f.corpora}"
        elif corpus in excluded_corpora:
            reason = f"corpus {corpus!r} excluded by recipe"
        elif f.singers and rec.meta.singer not in f.singers:
            reason = "singer not in recipe whitelist"
        elif rec.meta.singer in f.exclude_singers:
            reason = f"singer {rec.meta.singer!r} excluded by recipe"
        elif not f.machine_lyrics and (rec.meta.lyrics_source or "").startswith("asr:"):
            reason = "machine lyrics (asr) excluded by recipe"
        elif rec.meta.singer is None:
            reason = "singer is null — the timbre space needs singer labels"
        elif rec.meta.processing in f.exclude_processing:
            reason = f"processing {rec.meta.processing!r} excluded by recipe"
        elif not rec.status.cleaned or not (
                _variant_score(data_root, rec, recipe.alignment_variant) is not None
                if recipe.alignment_variant else rec.status.aligned):
            reason = "not cleaned+aligned yet" + (
                f" (no current {recipe.alignment_variant!r} alignment)"
                if recipe.alignment_variant else "")
        elif (score := (_variant_score(data_root, rec, recipe.alignment_variant)
                        if recipe.alignment_variant else rec.quality.align_score)) is None \
                or score < f.min_align_score:
            reason = f"align_score {score} < {f.min_align_score}"
        # agreement compares HUMAN lyrics with what Whisper heard; machine lyrics are
        # Whisper's text, so there is nothing to compare
        elif f.min_lyrics_agreement > 0 \
                and not (rec.meta.lyrics_source or "").startswith("asr:") and (
                (agree := _lyrics_agreement(data_root, rec.id)) is None
                or agree < f.min_lyrics_agreement):
            reason = f"lyrics agreement {agree} < {f.min_lyrics_agreement}"
        else:
            profile = _profile_of(song_dir(data_root, rec.id))
            if profile != recipe.profile:
                reason = (f"clean profile {profile!r} != recipe {recipe.profile!r} "
                          f"(re-run: signalml clean --profile {recipe.profile} --force, "
                          f"phones.json stays valid — timings are in seconds)")
        if reason:
            summary.skipped[rec.id] = reason
        else:
            selected.append(rec)
    return selected


def _cut_all(
    selected: list[ManifestRecord], recipe: DatasetRecipe, summary: BuildSummary,
    data_root: Path,
) -> tuple[list[ManifestRecord], dict[str, tuple[list[Clip], int]]]:
    """Segment every selected song up front, before a single wav is written.

    Clip time is the only honest measure of how much a speaker actually brings, and
    ``min_singer_minutes`` needs it before the write loop starts — otherwise a
    below-floor speaker's clips would be written and then have to be deleted. Reading
    the header (``sf.info``) instead of the samples keeps this pass cheap.
    """
    cut: dict[str, tuple[list[Clip], int]] = {}
    kept: list[ManifestRecord] = []
    gate = recipe.phrase_gate
    for rec in selected:
        sdir = song_dir(data_root, rec.id)
        suffix = (_variant_suffix(data_root, rec, recipe.alignment_variant) or ""
                  if recipe.alignment_variant else "")
        phones_path = sdir / "align" / f"phones{suffix}.json"
        if not phones_path.exists():
            summary.skipped[rec.id] = f"no {phones_path.name} (alignment variant missing)"
            continue
        phones = json.loads(phones_path.read_text(encoding="utf-8"))["phones"]
        blocked: list[tuple[float, float]] = []
        if gate.enabled:
            utts_path = sdir / "align" / f"utterances{suffix}.json"
            if not utts_path.exists():
                summary.skipped[rec.id] = (f"phrase_gate on but no {utts_path.name} "
                                           f"(align --phrases writes it)")
                continue
            utts = json.loads(utts_path.read_text(encoding="utf-8"))
            if gate.min_hnr_db is not None and rec.meta.source_quality in gate.quality_scope:
                quality = load_quality(utts_path.parent, utts_path.name, utts)
                if quality is None:
                    summary.skipped[rec.id] = (
                        f"phrase_gate min_hnr_db on but no current "
                        f"{quality_name(utts_path.name)} (signalml quality writes it)")
                    continue
                utts = [{**u, "hnr_db": q["hnr_db"]} for u, q in zip(utts, quality)]
                verdicts = _dereverb_verdicts(rec, recipe, data_root, suffix)
                if verdicts is not None:  # judge the audio the clip will actually use
                    utts = [{**u, "hnr_db": v["after"]["hnr_db"]} if v["keep"] else u
                            for u, v in zip(utts, verdicts)]
            for u in utts:
                why = phrase_fails(u, gate)
                if why:
                    blocked.append((u["start"], u["end"]))
                    summary.gated_phrases[why] = summary.gated_phrases.get(why, 0) + 1
                    summary.gated_sec += u["end"] - u["start"]
            phones = [p for p in phones if not any(
                bs <= (p["start"] + p["end"]) / 2 < be for bs, be in blocked)]
        info = sf.info(str(sdir / "clean" / "vocals.wav"))
        clips, dropped = segment_phones(
            phones, recipe.segmentation,
            audio_len_sec=info.frames / info.samplerate, blocked=blocked)
        if not clips:
            summary.skipped[rec.id] = "no usable clips after segmentation"
            continue
        cut[rec.id] = (clips, dropped)
        kept.append(rec)
    return kept, cut


def _dereverb_verdicts(rec: ManifestRecord, recipe: DatasetRecipe, data_root: Path,
                       suffix: str) -> list[dict] | None:
    """The current de-reverb verdicts for the alignment this build reads, or None."""
    use = recipe.dereverb
    if not use.enabled or rec.meta.source_quality not in use.scope:
        return None
    sdir = song_dir(data_root, rec.id)
    utts_path = sdir / "align" / f"utterances{suffix}.json"
    # stale de-reverbed audio (the vocal was re-cleaned since) counts as missing: it
    # would be spliced in sample for sample, at the old rate and gain
    if not (utts_path.exists() and dereverb_audio_is_current(sdir)):
        return None
    utts = json.loads(utts_path.read_text(encoding="utf-8"))
    return load_dereverb_verdicts(utts_path.parent, utts_path.name, utts)


def _drop_thin_singers(
    selected: list[ManifestRecord], cut: dict[str, tuple[list[Clip], int]],
    recipe: DatasetRecipe, summary: BuildSummary,
) -> list[ManifestRecord]:
    """Refuse speakers under ``min_singer_minutes``, all of their songs at once.

    A speaker with a couple of minutes still trains the shared acoustic backbone, but
    its embedding is noise-dominated — and for the voice bank (ARCHITECTURE §4) an
    undertrained timbre that renders as the corpus average is worse than an absent
    one, because the ECAPA novelty guard has nothing real to measure against.
    """
    floor = recipe.filters.min_singer_minutes
    if floor <= 0:
        return selected
    minutes: dict[str, float] = {}
    for rec in selected:
        clips, _ = cut[rec.id]
        minutes[rec.meta.singer] = minutes.get(rec.meta.singer, 0.0) + sum(
            c.end - c.start for c in clips) / 60
    kept = []
    for rec in selected:
        got = minutes[rec.meta.singer]
        if got < floor:
            summary.skipped[rec.id] = (
                f"singer {rec.meta.singer!r} has {got:.1f} min of clips across the "
                f"build < min_singer_minutes {floor}")
        else:
            kept.append(rec)
    return kept


def build(
    data_root: str | Path,
    *,
    recipe: DatasetRecipe | None = None,
    force: bool = False,
) -> BuildSummary:
    data_root = Path(data_root)
    recipe = recipe or load_dataset_recipe()
    if recipe.trainer == "variance":
        raise NotImplementedError(
            "variance datasets need note_seq/note_dur, which come from the transcriber "
            "pass, not from this build: run `dataset build` with trainer: acoustic "
            "(ph_num is emitted), then SOME's batch_infer.py over the result to add "
            "note_seq/note_dur to the same transcriptions.csv, then point a variance "
            "config at that directory. See docs/notes/note_transcription.md (D1)."
        )

    out_dir = data_root / "datasets" / recipe.name
    summary = BuildSummary(out_dir=out_dir)
    if out_dir.exists():
        if not force:
            raise FileExistsError(
                f"{out_dir} exists — datasets are pure functions of manifest+recipe; "
                f"rebuild with --force (or pick a new recipe name)"
            )
        shutil.rmtree(out_dir)

    manifest = Manifest.for_data_root(data_root)
    selected = _select(manifest, recipe, summary, data_root)
    if not selected:
        return summary

    selected, cut = _cut_all(selected, recipe, summary, data_root)
    selected = _drop_thin_singers(selected, cut, recipe, summary)
    if not selected:
        return summary

    singers = sorted({rec.meta.singer for rec in selected})
    spk_ids = {s: i for i, s in enumerate(singers)}
    names = speaker_names(singers)
    folder_singer: dict[str, str] = {}
    phones_used: set[str] = set()
    per_folder_rows: dict[str, list[tuple[str, str, str, str]]] = {}
    per_speaker_stats: dict[str, dict] = {
        s: {"clips": 0, "seconds": 0.0, "songs": 0,
            # carried into the card so a gender-filtered build is auditable after
            # the fact (mixed-gender corpora like MedleyDB tag gender per stem)
            "gender": next(r.meta.gender for r in selected if r.meta.singer == s)}
        for s in singers}
    licenses: set[str] = set()
    corpora: set[str] = set()
    align_scores: list[float] = []

    for rec in selected:
        sdir = song_dir(data_root, rec.id)
        audio, sr = sf.read(str(sdir / "clean" / "vocals.wav"), dtype="float32")
        if recipe.dereverb.enabled and rec.meta.source_quality in recipe.dereverb.scope:
            suffix = (_variant_suffix(data_root, rec, recipe.alignment_variant) or ""
                      if recipe.alignment_variant else "")
            verdicts = _dereverb_verdicts(rec, recipe, data_root, suffix)
            derev = None
            if verdicts is not None and any(v["keep"] for v in verdicts):
                derev, derev_sr = sf.read(str(sdir / "clean" / DEREVERB_WAV),
                                          dtype="float32")
                if derev_sr != sr or len(derev) != len(audio):
                    verdicts = None  # belt and braces: never splice mismatched audio
            if verdicts is None:
                summary.dereverb_missing += 1
            elif derev is not None:
                audio = compose_dereverb(audio, derev, sr, verdicts)
                summary.dereverb_songs += 1
                summary.dereverb_phrases += sum(v["keep"] for v in verdicts)
        clips, dropped = cut[rec.id]
        summary.dropped_clips += dropped

        folder = f"{names[rec.meta.singer]}-{rec.meta.language}"
        folder_singer[folder] = rec.meta.singer
        wavs_dir = out_dir / folder / "wavs"
        wavs_dir.mkdir(parents=True, exist_ok=True)
        for i, clip in enumerate(clips):
            name = f"{rec.id}_{i:03d}"
            lo, hi = int(round(clip.start * sr)), int(round(clip.end * sr))
            sf.write(str(wavs_dir / f"{name}.wav"), audio[lo:hi], sr,
                     subtype="PCM_16")
            # keep durations consistent with the written sample count
            durations = list(clip.durations)
            durations[-1] += (hi - lo) / sr - sum(durations)
            per_folder_rows.setdefault(folder, []).append((
                name,
                " ".join(clip.tokens),
                " ".join(f"{d:.6f}" for d in durations),
                " ".join(str(n) for n in clip.ph_num),
            ))
            phones_used.update(clip.tokens)
            per_speaker_stats[rec.meta.singer]["clips"] += 1
            per_speaker_stats[rec.meta.singer]["seconds"] += clip.end - clip.start
        per_speaker_stats[rec.meta.singer]["songs"] += 1
        summary.songs_used.append(rec.id)
        summary.clips += len(clips)
        summary.seconds += sum(c.end - c.start for c in clips)
        licenses.add(rec.meta.license_note or "(none recorded)")
        corpora.add(rec.meta.corpus or UNTAGGED)
        align_scores.append(
            _variant_score(data_root, rec, recipe.alignment_variant)
            if recipe.alignment_variant else rec.quality.align_score)

    for folder, rows in per_folder_rows.items():
        with open(out_dir / folder / "transcriptions.csv", "w", newline="",
                  encoding="utf-8") as fh:
            writer = csv.writer(fh)
            # ph_num (word division) is required for variance duration prediction and
            # by SOME's dataset mode, which writes note_seq/note_dur back into this
            # same file. The acoustic binarizer reads by column name and ignores it.
            writer.writerow(["name", "ph_seq", "ph_dur", "ph_num"])
            writer.writerows(rows)

    _write_dictionary(out_dir, phones_used, recipe.filters.language)
    _write_trainer_config(out_dir, recipe, folder_singer, names, spk_ids,
                          per_folder_rows, phones_used)
    _write_card(out_dir, recipe, summary, per_speaker_stats, spk_ids, licenses,
                corpora, align_scores)
    return summary


def _write_dictionary(out_dir: Path, phones_used: set[str], language: str) -> None:
    """Identity dictionary: phoneme-level input, each phone maps to itself (plus the
    global SP/AP tokens, which the trainer treats specially and must not be listed)."""
    phones = sorted(p for p in phones_used if p not in (SP, AP))
    lines = [f"{p}\t{p}" for p in phones]
    (out_dir / f"dictionary_{language}.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


def _write_trainer_config(
    out_dir: Path,
    recipe: DatasetRecipe,
    folder_singer: dict[str, str],
    speakers: dict[str, str],
    spk_ids: dict[str, int],
    per_folder_rows: dict[str, list[tuple[str, str, str, str]]],
    phones_used: set[str],
) -> None:
    profile = active_profile(recipe.profile)
    opts = recipe.trainer_opts
    lang = recipe.filters.language
    datasets_cfg = []
    for folder in sorted(per_folder_rows):
        singer = folder_singer[folder]
        clip_names = [row[0] for row in per_folder_rows[folder]]
        datasets_cfg.append({
            "raw_data_dir": (out_dir / folder).resolve().as_posix(),
            "speaker": speakers[singer],
            "spk_id": spk_ids[singer],
            "language": lang,
            "test_prefixes": clip_names[: recipe.test_clips_per_speaker],
        })

    config = {
        "base_config": ["configs/acoustic.yaml"],
        "dictionaries": {
            lang: (out_dir / f"dictionary_{lang}.txt").resolve().as_posix()},
        "extra_phonemes": [],
        # AP (breath) and SP (silence) are *global* phonemes in their phoneme set:
        # both always exist, and their binarizer refuses a dataset that never uses
        # one ("phonemes are not covered in transcriptions"). We do not detect
        # breaths yet, so AP is merged into SP — breaths train as silence, which is
        # what they already are in our alignments. Undo the merge (and rebuild) the
        # day S4/S5 emits AP.
        "merged_phoneme_groups": ([] if AP in phones_used else [[AP, SP]]),
        "datasets": datasets_cfg,
        "binary_data_dir": (out_dir / "binary").resolve().as_posix(),
        "binarization_args": {"num_workers": opts.binarization_workers},
        "pe": opts.pe,
        "hnsep": opts.hnsep,
        "use_lang_id": False,
        "num_lang": 1,
        "use_spk_id": True,
        "num_spk": len(spk_ids),
        # audio contract comes from OUR profile (matches their defaults at prod, Q11)
        "audio_sample_rate": profile.sample_rate,
        "audio_num_mel_bins": profile.n_mels,
        "hop_size": profile.hop_length,
        "fft_size": profile.n_fft,
        "win_size": profile.win_length,
        "fmax": profile.fmax or profile.sample_rate // 2,
        "mel_base": "e",
        # community NC checkpoint = dev preview ONLY (Q4); own vocoder replaces it
        "vocoder": opts.vocoder,
        "vocoder_ckpt": opts.vocoder_ckpt,
        # dev profile has no matching vocoder checkpoint — skip vocoder validation
        "val_with_vocoder": (recipe.profile == "prod"
                             if opts.val_with_vocoder is None
                             else opts.val_with_vocoder),
        # batch sizing is a property of the box, not the data: defaults fit an 8 GB
        # card, the rig recipes raise them (their template defaults: 50000 / 64)
        "max_batch_frames": opts.max_batch_frames,
        "max_batch_size": opts.max_batch_size,
    }
    for key, value in (("hnsep_ckpt", opts.hnsep_ckpt),
                       ("max_updates", opts.max_updates),
                       ("val_check_interval", opts.val_check_interval),
                       ("num_ckpt_keep", opts.num_ckpt_keep),
                       ("permanent_ckpt_start", opts.permanent_ckpt_start),
                       ("permanent_ckpt_interval", opts.permanent_ckpt_interval)):
        if value is not None:
            config[key] = value
    config.update(opts.extra)  # validated against PROFILE_OWNED_KEYS at load time
    (out_dir / f"config_{recipe.trainer}.yaml").write_text(
        "# GENERATED by `signalml dataset build` — edit the recipe, not this file.\n"
        "# License note: the referenced community vocoder ckpt is CC BY-NC (dev\n"
        "# preview only, Q4); nothing rendered with it ships.\n"
        + yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8")


def _write_card(
    out_dir: Path,
    recipe: DatasetRecipe,
    summary: BuildSummary,
    per_speaker_stats: dict[str, dict],
    spk_ids: dict[str, int],
    licenses: set[str],
    corpora: set[str],
    align_scores: list[float],
) -> None:
    lines = [
        f"# Dataset card — {recipe.name}",
        f"\nBuilt {_dt.date.today().isoformat()} by `signalml dataset build` "
        f"(pure function of manifest + this recipe; rebuildable byte-for-byte).",
        f"\n- trainer: {recipe.trainer}   profile: **{recipe.profile}**",
        f"- songs: {len(summary.songs_used)}   clips: {summary.clips}   "
        f"hours: {summary.seconds / 3600:.2f}   dropped clips: {summary.dropped_clips}",
        f"- alignment: phones{'.' + recipe.alignment_variant if recipe.alignment_variant else ''}"
        f".json   phrase gate: "
        + (f"{sum(summary.gated_phrases.values())} phrase(s), "
           f"{summary.gated_sec / 60:.1f} min left out {dict(summary.gated_phrases)}"
           if recipe.phrase_gate.enabled else "off"),
        "- dereverb: " + (
            f"{summary.dereverb_phrases} phrase(s) in {summary.dereverb_songs} song(s) "
            f"from clean/{DEREVERB_WAV}; {summary.dereverb_missing} in-scope song(s) "
            f"without current verdicts or audio used the original"
            if recipe.dereverb.enabled else "off"),
        f"- align_score range: {min(align_scores):.3f}–{max(align_scores):.3f}"
        if align_scores else "- align_score range: n/a",
        "\n## Recipe\n\n```yaml",
        yaml.safe_dump(recipe.model_dump(), allow_unicode=True, sort_keys=False).rstrip(),
        "```",
        "\n## Speakers (spk_id table — voice-bank identities)\n",
        "| spk_id | singer | gender | songs | clips | minutes |",
        "|---|---|---|---|---|---|",
    ]
    for singer, sid in sorted(spk_ids.items(), key=lambda kv: kv[1]):
        s = per_speaker_stats[singer]
        lines.append(f"| {sid} | {singer} | {s['gender'] or '?'} | {s['songs']} | "
                     f"{s['clips']} | {s['seconds'] / 60:.1f} |")
    lines += [
        "\n## Corpora\n",
        *[f"- {name}" for name in sorted(corpora)],
        "\n## License roll-up\n",
        *[f"- {note}" for note in sorted(licenses)],
        "\n## Skipped records\n",
        *([f"- {rid}: {reason}" for rid, reason in sorted(summary.skipped.items())]
          or ["- none"]),
        "",
    ]
    (out_dir / "dataset_card.md").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------- variance config

# Their binarizer reads these by name from transcriptions.csv. ph_num is always
# needed; the note columns only when pitch is predicted (docs/BestPractices.md).
VARIANCE_COLUMNS = ("name", "ph_seq", "ph_dur", "ph_num")
PITCH_COLUMNS = ("note_seq", "note_dur")
# the audio half of the acoustic config (what _write_trainer_config takes from the
# profile), copied whole into a variance config built on top of it
VARIANCE_AUDIO_KEYS = ("audio_sample_rate", "audio_num_mel_bins", "hop_size", "fft_size",
                       "win_size", "fmax", "mel_base")


@dataclass
class VarianceConfig:
    path: Path
    speakers: int
    predict_dur: bool
    predict_pitch: bool
    binary_data_dir: Path
    dropped_all_rest: list[str] = field(default_factory=list)  # clip names


def _csv_columns(folder: Path) -> list[str]:
    csv_path = folder / "transcriptions.csv"
    if not csv_path.exists():
        return []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        return next(csv.reader(fh), [])


def drop_all_rest_clips(folder: Path) -> list[str]:
    """Remove clips whose transcribed notes are all ``rest`` from a speaker folder's
    transcriptions.csv, backing the file up once as transcriptions.pre_rest_filter.csv.

    The transcriber hears no sung note in a whispered or spoken passage, and the
    variance binarizer asserts on such a clip and aborts the whole run. Their loss is
    negligible (a handful of clips in the first full run). Returns the dropped names."""
    import csv
    import shutil

    csv_path = folder / "transcriptions.csv"
    with open(csv_path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "note_seq" not in rows[0]:
        return []
    keep = [r for r in rows if any(n != "rest" for n in r["note_seq"].split())]
    if len(keep) == len(rows):
        return []
    backup = folder / "transcriptions.pre_rest_filter.csv"
    if not backup.exists():
        shutil.copyfile(csv_path, backup)
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(keep)
    return [r["name"] for r in rows if r not in keep]


def write_variance_config(
    dataset_dir: str | Path,
    *,
    predict_dur: bool = True,
    predict_pitch: bool = True,
    trainer_opts: TrainerOpts | None = None,
    force: bool = False,
) -> VarianceConfig:
    """Generate a variance trainer config beside an existing acoustic dataset.

    A variance dataset *is* the acoustic dataset - same wavs, same transcriptions.csv,
    extra columns - so this writes a config rather than copying gigabytes of audio
    (their BestPractices: "extend an acoustic dataset"). The binarized output must
    still go somewhere of its own: different binarizer, different tensors.

    The acoustic config is the input, not the recipe: it records what was actually
    built, and by the time notes are transcribed the recipe may have moved on.
    """
    dataset_dir = Path(dataset_dir)
    acoustic_path = dataset_dir / "config_acoustic.yaml"
    if not acoustic_path.exists():
        raise FileNotFoundError(
            f"{acoustic_path} not found — build the acoustic dataset first: "
            f"signalml dataset build --recipe configs/dataset.<recipe>.yaml")
    acoustic = yaml.safe_load(acoustic_path.read_text(encoding="utf-8")) or {}
    out_path = dataset_dir / "config_variance.yaml"
    if out_path.exists() and not force:
        raise FileExistsError(f"{out_path} exists — rewrite it with --force")

    problems: list[str] = []
    for entry in acoustic.get("datasets", []):
        folder = Path(entry["raw_data_dir"])
        columns = _csv_columns(folder)
        if not columns:
            problems.append(f"{folder.name}: no transcriptions.csv")
            continue
        missing = [c for c in VARIANCE_COLUMNS if c not in columns]
        if missing:
            problems.append(f"{folder.name}: missing {missing} — rebuild the dataset "
                            f"(ph_num arrived 2026-09-22)")
        if predict_pitch:
            no_notes = [c for c in PITCH_COLUMNS if c not in columns]
            if no_notes:
                problems.append(
                    f"{folder.name}: missing {no_notes} — run the transcriber over "
                    f"this dataset (SOME batch_infer.py, docs/notes/note_transcription.md) "
                    f"or generate the config with predict_pitch off")
    if problems:
        raise RuntimeError("variance config refused:\n  " + "\n  ".join(problems))

    dropped: list[str] = []
    if predict_pitch:
        for entry in acoustic.get("datasets", []):
            dropped += drop_all_rest_clips(Path(entry["raw_data_dir"]))

    opts = trainer_opts or TrainerOpts()
    config = {
        "base_config": ["configs/variance.yaml"],
        "dictionaries": acoustic.get("dictionaries", {}),
        "extra_phonemes": acoustic.get("extra_phonemes", []),
        "merged_phoneme_groups": acoustic.get("merged_phoneme_groups", []),
        "datasets": acoustic.get("datasets", []),
        # its own binary dir: the variance binarizer writes different tensors, and
        # pointing both at one directory silently mixes them
        "binary_data_dir": (dataset_dir / "binary_variance").resolve().as_posix(),
        "binarization_args": {"num_workers": opts.binarization_workers},
        "pe": acoustic.get("pe", opts.pe),
        "hnsep": acoustic.get("hnsep", opts.hnsep),
        "use_lang_id": acoustic.get("use_lang_id", False),
        "num_lang": acoustic.get("num_lang", 1),
        "use_spk_id": acoustic.get("use_spk_id", True),
        "num_spk": acoustic.get("num_spk", 1),
        # the audio contract follows the acoustic dataset it extends (D5) - all of it:
        # `signalml train` checks it against configs/audio.yaml only when every key
        # is present, so a partial copy silently skipped that check for variance runs
        **{key: acoustic.get(key) for key in VARIANCE_AUDIO_KEYS},
        "predict_dur": predict_dur,
        "predict_pitch": predict_pitch,
        # the three that need breathiness/voicing/tension features stay off: they
        # would drag in the NN harmonic-noise separator we deliberately avoid
        "predict_energy": False,
        "predict_breathiness": False,
        "predict_voicing": False,
        "predict_tension": False,
        "max_batch_frames": opts.max_batch_frames,
        "max_batch_size": opts.max_batch_size,
    }
    for key, value in (("max_updates", opts.max_updates),
                       ("val_check_interval", opts.val_check_interval),
                       ("num_ckpt_keep", opts.num_ckpt_keep),
                       ("permanent_ckpt_start", opts.permanent_ckpt_start),
                       ("permanent_ckpt_interval", opts.permanent_ckpt_interval)):
        if value is not None:
            config[key] = value
    config.update(opts.extra)

    out_path.write_text(
        "# GENERATED by `signalml dataset variance-config` — edit the recipe, not\n"
        "# this file. It extends the acoustic dataset in this directory: same\n"
        "# wavs, same transcriptions.csv, its own binary_data_dir.\n"
        + yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8")
    return VarianceConfig(
        path=out_path,
        speakers=len(config["datasets"]),
        predict_dur=predict_dur,
        predict_pitch=predict_pitch,
        dropped_all_rest=dropped,
        binary_data_dir=Path(config["binary_data_dir"]),
    )
