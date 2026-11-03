"""signalml CLI — stage entrypoints land phase by phase (docs/MIGRATION_PLAN.md).

Implemented: ``manifest scan`` and ``acquire`` (P1). Everything else is a stub that
reports which migration phase it lands in.
"""

from __future__ import annotations

import argparse
import sys

# stub stage name -> (migration phase, one-line description)
STAGES: dict[str, tuple[str, str]] = {
    "acquire": ("P1", "download audio via yt-dlp into raw/ + manifest records"),
    "manifest": ("P1", "manifest utilities (scan/backfill)"),
    "harvest": ("P1", "curated channels: plan, then ingest hand downloads"),
    "separate": ("P2", "stem separation with Demucs htdemucs_ft"),
    "clean": ("P3", "resample/loudness-normalize/filter vocal stems"),
    "align": ("P5", "MFA alignment -> align/phones.json (MFA IPA)"),
    "score": ("P6", "score JSON tools: validate / from-midi / phoneset"),
    "lyrics": ("P5a", "Whisper lyrics for songs without a lyrics.txt (Q14)"),
    "transcribe": ("P5b", "note labels for the variance model (D1)"),
    "features": ("P4", "mel/F0/BPM/key feature extraction"),
    "dataset": ("P7", "build binarized training datasets from the manifest"),
    "train": ("P7", "train acoustic/variance/vocoder models"),
    "voice": ("P7", "voice bank: sample/validate/persist voice profiles"),
    "sing": ("P8", "score.json + voice profile (+ backing WAV) -> mixed mono WAV"),
    "render": ("P9", "render MIDI backing tracks (symbolic-first instrumental)"),
}

_IMPLEMENTED = {"manifest", "acquire", "harvest", "separate", "clean", "features", "align",
                "score", "dataset", "train", "transcribe", "lyrics", "sing"}


def _cmd_manifest_scan(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root, scan_directory

    data_root = resolve_data_root(args.data_root)
    manifest, new_records = scan_directory(
        data_root,
        subpath=args.path,
        language=args.language,
        gender=args.gender,
        singer=args.singer,
        source_quality=args.source_quality,
        corpus=args.corpus,
    )
    manifest.save()
    print(f"Scanned {data_root / args.path}: {len(new_records)} new record(s), "
          f"{len(manifest)} total in {manifest.path}")
    missing_lyrics = [r.id for r in new_records if not r.meta.has_lyrics]
    if missing_lyrics:
        print(f"WARNING: {len(missing_lyrics)} new record(s) without a lyrics .txt sidecar: "
              f"{', '.join(missing_lyrics[:10])}{' ...' if len(missing_lyrics) > 10 else ''}")
    return 0


def _cmd_acquire(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .stages.acquire import acquire, read_url_list

    urls = list(args.url)
    if args.urls:
        urls.extend(read_url_list(args.urls))
    if not urls:
        print("acquire: no URLs given (pass URLs or --urls FILE)", file=sys.stderr)
        return 1

    summary = acquire(urls, resolve_data_root(args.data_root), language=args.language)
    print(f"acquire: {len(summary.added)} added, "
          f"{len(summary.skipped_known_url) + len(summary.skipped_known_checksum)} skipped, "
          f"{len(summary.failed)} failed")
    for url, err in summary.failed.items():
        print(f"  FAILED {url}: {err}", file=sys.stderr)
    return 0 if not summary.failed else 1


def _cmd_harvest_plan(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .ingest.harvest import corpus_youtube_ids, list_channel, plan_channel, save_plan
    from .manifest import Manifest, resolve_data_root

    data_root = resolve_data_root(args.data_root)
    entries = list_channel(args.channel)
    have = corpus_youtube_ids(Manifest.for_data_root(data_root))
    plan = plan_channel(entries, args.singer, channel=args.channel, have_ids=have,
                        cap=args.cap, versions=args.versions, prefer=args.prefer or [],
                        license=args.license, gender=args.gender)
    out = Path(args.out) if args.out else data_root / "acquire_lists"
    jpath, mpath = save_plan(plan, out)
    mins = sum(e.duration for e in plan.picked) / 60
    print(f"harvest plan {plan.singer}: {len(entries)} uploads -> {len(plan.picked)} songs "
          f"({mins:.0f} min)")
    for e in plan.picked:
        print(f"  {e.duration // 60}:{e.duration % 60:02d}  {e.title}")
    print(f"checklist: {mpath}")
    print(f"plan:      {jpath}")
    if not plan.license:
        print("NOTE: no --license given; record the licence terms so they reach "
              "license_note")
    return 0


def _cmd_harvest_fetch(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .ingest.fetch import fetch

    urls = list(args.url)
    if args.urls:
        # utf-8-sig: Notepad's "UTF-8 with BOM" would glue U+FEFF onto the first URL
        urls += Path(args.urls).read_text(encoding="utf-8-sig").splitlines()
    if not urls:
        print("harvest fetch: no URLs (pass them, or --urls FILE)", file=sys.stderr)
        return 1
    s = fetch(urls, args.singer, args.out)
    print(f"harvest fetch {args.singer}: {len(s.fetched)} downloaded, "
          f"{len(s.already)} already there, {len(s.failed)} failed")
    for url, err in s.failed.items():
        print(f"  FAILED {url}: {err}")
    print(f"next: paste lyrics into each lyrics.txt under {Path(args.out) / args.singer}, "
          f"then: signalml manifest import-batch --src \"{args.out}\" --batch <name>")
    return 0 if not s.failed else 1


def _cmd_harvest_inbox(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .ingest.harvest import PLAN_SUFFIX, ingest_inbox, load_plans
    from .manifest import resolve_data_root

    data_root = resolve_data_root(args.data_root)
    plan_paths = [Path(p) for p in args.plan] if args.plan else \
        sorted((data_root / "acquire_lists").glob(f"*{PLAN_SUFFIX}"))
    if not plan_paths:
        print("harvest inbox: no plans found - run `signalml harvest plan` first",
              file=sys.stderr)
        return 1
    s = ingest_inbox(data_root, Path(args.inbox), load_plans(plan_paths), batch=args.batch)
    print(f"harvest inbox: {len(s.placed)} placed, {len(s.already_present)} already present, "
          f"{len(s.new_records)} new manifest records, {len(s.unmatched)} unmatched")
    for f in s.unmatched:
        print(f"  UNMATCHED {f.name}  (no plan id or unique title in the name)")
    for singer, miss in s.missing.items():
        print(f"  still missing for {singer}: {len(miss)}")
        for e in miss:
            print(f"    {e.url}  {e.title}")
    return 0


def _cmd_separate(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .stages.separate import load_separate_config, separate

    cfg = load_separate_config(args.config)
    if args.model:
        cfg = cfg.model_copy(update={"model": args.model})
    if args.device:
        cfg = cfg.model_copy(update={"device": args.device})

    summary = separate(
        resolve_data_root(args.data_root), cfg=cfg, force=args.force, limit=args.limit
    )
    print(f"separate: {len(summary.separated)} separated, "
          f"{len(summary.skipped)} already done, {len(summary.failed)} failed")
    for rid, err in summary.failed.items():
        print(f"  FAILED {rid}: {err}", file=sys.stderr)
    return 0 if not summary.failed else 1


def _cmd_clean(args: argparse.Namespace) -> int:
    from .config import active_profile
    from .manifest import resolve_data_root
    from .stages.clean import clean, load_clean_config

    try:
        summary = clean(
            resolve_data_root(args.data_root),
            cfg=load_clean_config(args.config),
            profile=active_profile(args.profile) if args.profile else None,
            force=args.force,
            limit=args.limit,
        )
    except ValueError as exc:
        print(f"clean: {exc}", file=sys.stderr)
        return 1
    print(f"clean: {len(summary.cleaned)} cleaned, "
          f"{len(summary.skipped)} skipped, {len(summary.failed)} failed")
    for rid, err in summary.failed.items():
        print(f"  FAILED {rid}: {err}", file=sys.stderr)
    return 0 if not summary.failed else 1


def _cmd_features(args: argparse.Namespace) -> int:
    from .config import active_profile
    from .manifest import resolve_data_root
    from .stages.features import features, load_features_config

    cfg = load_features_config(args.config)
    if args.f0_method:
        cfg = cfg.model_copy(update={"f0_method": args.f0_method})

    summary = features(
        resolve_data_root(args.data_root),
        cfg=cfg,
        profile=active_profile(args.profile),
        force=args.force,
        limit=args.limit,
    )
    print(f"features: {len(summary.featurized)} featurized, "
          f"{len(summary.skipped)} skipped, {len(summary.failed)} failed")
    for rid, err in summary.failed.items():
        print(f"  FAILED {rid}: {err}", file=sys.stderr)
    return 0 if not summary.failed else 1


def _cmd_manifest_import_batch(args: argparse.Namespace) -> int:
    from .ingest.batch import import_batch
    from .manifest import resolve_data_root

    licenses = {}
    for item in args.license or []:
        singer, sep, note = item.partition("=")
        if not sep or not singer.strip() or not note.strip():
            print(f"import-batch: --license wants SINGER=NOTE, got {item!r}", file=sys.stderr)
            return 1
        licenses[singer.strip()] = note.strip()
    s = import_batch(args.src, resolve_data_root(args.data_root), batch=args.batch,
                     genre=args.genre, processing=args.processing, licenses=licenses,
                     language=args.language, gender=args.gender)
    print(f"import-batch {args.batch}: {len(s.placed)} placed, {len(s.already_present)} "
          f"already present, {len(s.new_records)} new manifest record(s)")
    for song, why in s.skipped.items():
        print(f"  SKIPPED {song}: {why}")
    if s.new_records:
        print("next: signalml separate, then signalml clean --profile prod, then "
              "signalml lyrics --check, then signalml align")
    return 0


def _cmd_manifest_import_stems(args: argparse.Namespace) -> int:
    from .manifest import import_stem_folders, resolve_data_root

    manifest, new_records, skipped = import_stem_folders(
        resolve_data_root(args.data_root),
        subpath=args.path,
        language=args.language,
        gender=args.gender,
        source_quality=args.source_quality,
        corpus=args.corpus,
    )
    manifest.save()
    dupes = sum(1 for r in skipped.values() if "duplicate" in r)
    print(f"import-stems: {len(new_records)} imported, {len(skipped)} skipped "
          f"({dupes} duplicates of existing records)")
    for folder, reason in sorted(skipped.items()):
        if "duplicate" not in reason:  # duplicates are expected; keep the noise down
            print(f"  SKIPPED {folder}: {reason}", file=sys.stderr)
    missing_singer = [r.id for r in new_records if not r.meta.singer]
    if missing_singer:
        print(f"WARNING: {len(missing_singer)} imported record(s) without SINGER in "
              f"META.txt: {', '.join(missing_singer[:10])}"
              f"{' ...' if len(missing_singer) > 10 else ''}")
    return 0


def _cmd_manifest_import_medleydb(args: argparse.Namespace) -> int:
    from .ingest.medleydb import import_medleydb
    from .manifest import resolve_data_root

    instruments = [i.strip() for i in args.instruments.split(",") if i.strip()]
    manifest, new_records, skipped, planned = import_medleydb(
        resolve_data_root(args.data_root),
        audio_roots=args.audio_root,
        metadata_dir=args.metadata_dir,
        instruments=instruments,
        level=args.level,
        melody_only=args.melody_only,
        include_bleed=not args.exclude_bleed,
        include_mixed=args.allow_mixed,
        language=args.language,
        overrides_path=args.overrides,
        dry_run=args.dry_run,
    )
    for plan in planned:  # exactly the tags that land in the manifest
        print(f"  {plan.stem.label:46s} {plan.gender} {plan.language or '??':2s} "
              f"{plan.processing:8s} {plan.singer} — {plan.song}"
              f"{' [BLEED]' if plan.stem.has_bleed else ''}")
    off_machine = sum(1 for r in skipped.values() if "not on this machine" in r)
    for label, reason in sorted(skipped.items()):
        if "not on this machine" not in reason:  # expected for a partial download
            print(f"  SKIPPED {label}: {reason}", file=sys.stderr)
    if args.dry_run:
        from .manifest import probe_audio

        hours = sum(probe_audio(p.stem.audio_path)[0] or 0.0 for p in planned) / 3600
        print(f"import-medleydb (dry run): {len(planned)} stem(s) would be imported, "
              f"~{hours:.2f} h; {off_machine} track(s) not downloaded")
        return 0
    manifest.save()
    genders = sorted({rec.meta.gender for rec in new_records})
    print(f"import-medleydb: {len(new_records)} imported (gender {genders}), "
          f"{len(skipped) - off_machine} skipped, "
          f"{off_machine} track(s) not downloaded")
    if new_records:
        print("NOTE: MedleyDB ships no lyrics — these records are vocoder/timbre data "
              "until a .txt sidecar sits next to each source stem; `align` refuses "
              "them meanwhile. Licence CC BY-NC-SA 4.0 is recorded on every record.")
    return 0


def _cmd_manifest_import_gtsinger(args: argparse.Namespace) -> int:
    from .ingest.gtsinger import import_gtsinger
    from .manifest import resolve_data_root

    genders = [g.strip() for g in args.genders.split(",") if g.strip()]
    manifest, new_records, skipped, groups = import_gtsinger(
        resolve_data_root(args.data_root), root=args.path, genders=genders,
        language=args.language, limit=args.limit, dry_run=args.dry_run)
    singers = sorted({g.singer for g in groups})
    print(f"{len(groups)} take(s) from {len(singers)} singer(s) {singers}")
    native = {k: r for k, r in skipped.items() if r.startswith("native:")}
    for label, reason in sorted(skipped.items()):
        if "checksum" not in reason and "spoken reading" not in reason \
                and label not in native:
            print(f"  SKIPPED {label}: {reason}", file=sys.stderr)
    if native:
        print(f"  {len(native)} take(s) imported UNALIGNED with align/phones.native.json "
              f"(no IPA mapping): e.g. {next(iter(native.values()))}")
    if args.dry_run:
        print(f"import-gtsinger (dry run): {len(groups)} take(s) would be imported")
        return 0
    manifest.save()
    failed = sum(1 for r in skipped.values() if r.startswith("failed"))
    print(f"import-gtsinger: {len(new_records)} imported, {failed} failed, "
          f"{len(manifest)} records total")
    if any(r.status.aligned for r in new_records):
        print("next: signalml clean --profile prod (aligned already: manual TextGrids). "
              "Licence CC BY-NC-SA 4.0 - non-commercial.")
    if native:
        print("unaligned takes: clean --profile prod, then either a reviewed phone mapping "
              "of phones.native.json or the normal Whisper -> align path for that language")
    return 1 if failed and not new_records else 0


def _cmd_manifest_import_csd(args: argparse.Namespace) -> int:
    from .ingest.csd import import_csd
    from .manifest import resolve_data_root

    manifest, new_records, skipped = import_csd(
        resolve_data_root(args.data_root), root=args.path, language=args.language,
        limit=args.limit)
    for stem, reason in sorted(skipped.items()):
        if "checksum" not in reason:
            print(f"  SKIPPED {stem}: {reason}", file=sys.stderr)
    manifest.save()
    print(f"import-csd: {len(new_records)} imported, {len(skipped)} skipped, "
          f"{len(manifest)} records total")
    if new_records:
        print("next: signalml clean --profile prod, Whisper (asr.json), lyrics --resolve, "
              "align --phrases. Licence CC BY-NC-SA 4.0 - non-commercial.")
    return 0


def _cmd_manifest_import_acapella(args: argparse.Namespace) -> int:
    """import-ravdess / import-vocadito: lyrics-sidecar a cappella corpora."""
    import soundfile as sf

    from .manifest import resolve_data_root

    def split(value: str) -> list[str]:
        return [v.strip() for v in value.split(",") if v.strip()]

    name = args.corpus_name
    if name == "ravdess":
        from .ingest.ravdess import import_ravdess as run
        kwargs = {"genders": split(args.genders)}
    elif name == "m4singer":
        from .ingest.m4singer import import_m4singer as run
        kwargs = {"genders": split(args.genders)}
    else:
        from .ingest.vocadito import import_vocadito as run
        kwargs = {"languages": split(args.languages)}
    manifest, new_records, skipped, takes = run(
        resolve_data_root(args.data_root), root=args.path, limit=args.limit,
        dry_run=args.dry_run, **kwargs)
    singers = sorted({t.singer for t in takes})
    genders = {str(g): sum(1 for t in takes if t.gender == g) for g in ("F", "M", None)}
    hours = sum(sf.info(str(s)).duration for t in takes for s in t.segments) / 3600
    print(f"{len(takes)} take(s), {hours:.2f} h, {len(singers)} singer(s), "
          f"takes by gender {genders}")
    for label, reason in sorted(skipped.items()):
        if "checksum" not in reason:
            print(f"  SKIPPED {label}: {reason}", file=sys.stderr)
    if args.dry_run:
        print(f"import-{name} (dry run): {len(takes)} take(s) would be imported")
        return 0
    manifest.save()
    failed = sum(1 for r in skipped.values() if r.startswith("failed"))
    print(f"import-{name}: {len(new_records)} imported, {failed} failed, "
          f"{len(manifest)} records total")
    if new_records:
        print("next: signalml clean --profile prod, Whisper (asr.json), lyrics --resolve, "
              "align --phrases")
    return 1 if failed and not new_records else 0


def _cmd_manifest_import_nus48e(args: argparse.Namespace) -> int:
    import soundfile as sf

    from .ingest.nus48e import import_nus48e
    from .manifest import resolve_data_root

    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    manifest, new_records, skipped, takes = import_nus48e(
        resolve_data_root(args.data_root), root=args.path, parts=parts, limit=args.limit,
        dry_run=args.dry_run)
    by_part = {p: sum(sf.info(str(t.wav)).duration for t in takes if t.part == p) / 3600
               for p in parts}
    print(f"{len(takes)} take(s) from {len({t.singer for t in takes})} singer(s); hours "
          + ", ".join(f"{p} {h:.2f}" for p, h in by_part.items()))
    for label, reason in sorted(skipped.items()):
        if "checksum" not in reason:
            print(f"  SKIPPED {label}: {reason}", file=sys.stderr)
    if args.dry_run:
        print(f"import-nus48e (dry run): {len(takes)} take(s) would be imported")
        return 0
    manifest.save()
    failed = sum(1 for r in skipped.values() if r.startswith("failed"))
    print(f"import-nus48e: {len(new_records)} imported, {failed} failed, "
          f"{len(manifest)} records total")
    if new_records:
        print("next: set gender (review), signalml clean --profile prod (aligned already: "
              "manual phone labels; read takes are domain=spoken)")
    return 1 if failed and not new_records else 0


def _cmd_manifest_import_multitrack(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .ingest.multitrack import import_multitrack
    from .manifest import resolve_data_root

    batch = args.batch or Path(args.path).name
    manifest, new_records, report = import_multitrack(
        resolve_data_root(args.data_root), root=args.path, batch=batch,
        dry_run=args.dry_run, replan=args.replan)
    for folder, reason in report["folders_skipped"].items():
        print(f"  SKIPPED folder {folder}: {reason}", file=sys.stderr)
    print(f"import-multitrack{' (dry run)' if args.dry_run else ''}: "
          f"{report['kept_tracks']} vocal track(s) kept of {report['folders']} folder(s) "
          f"({report['planned_now']} folder(s) analysed now, the rest carried over)")
    for role, hours in report["kept_sung_hours_by_role"].items():
        print(f"  kept {role:15s} {hours:6.2f} h sung")
    for reason, n in report["dropped_vocal_tracks_by_reason"].items():
        print(f"  dropped {n:4d}  {reason}")
    print(f"  full decisions: RAW/{batch}/import_report.json")
    if args.dry_run:
        return 0
    manifest.save()
    print(f"{len(new_records)} imported, {len(manifest)} records total")
    if new_records:
        print("next: singer/gender from the voice (records stay out of datasets until "
              "both are set), clean --profile prod, Whisper lyrics draft, align --phrases.")
    return 0


def _cmd_manifest_import_vocalset(args: argparse.Namespace) -> int:
    from .ingest.vocalset import import_vocalset, summarize
    from .manifest import resolve_data_root

    def _split(value):
        return [v.strip() for v in value.split(",") if v.strip()] if value else None

    manifest, new_records, skipped, selected = import_vocalset(
        resolve_data_root(args.data_root),
        root=args.path,
        genders=_split(args.genders) or ["F"],
        contexts=_split(args.contexts),
        techniques=_split(args.techniques),
        language=args.language,
        limit=args.limit,
        dry_run=args.dry_run,
    )
    print(summarize(selected))
    for label, reason in sorted(skipped.items()):
        if "checksum" not in reason:  # re-runs are expected to hit those
            print(f"  SKIPPED {label}: {reason}", file=sys.stderr)
    if args.dry_run:
        print(f"import-vocalset (dry run): {len(selected)} file(s) would be imported")
        return 0
    manifest.save()
    already = sum(1 for r in skipped.values() if "checksum" in r)
    print(f"import-vocalset: {len(new_records)} imported, {already} already in the "
          f"manifest, {len(manifest)} records total")
    if new_records:
        print("NOTE: VocalSet is sung on isolated vowels — no lyrics, so language is "
              "left null and these stay out of `en` acoustic datasets. Licence CC BY "
              "4.0 (the only permissive corpus here).")
    return 0


def _cmd_manifest_set_corpus(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root, set_corpus

    ids = [i.strip() for i in args.ids.split(",") if i.strip()] if args.ids else None
    manifest, changes = set_corpus(
        resolve_data_root(args.data_root),
        corpus=args.name,
        ids=ids,
        only_untagged=not args.force,
    )
    manifest.save()
    for rid, old, new in changes:
        print(f"  {rid}: corpus {old!r} -> {new!r}")
    print(f"set-corpus: {len(changes)} record(s) tagged {args.name!r}")
    return 0


def _cmd_manifest_retag(args: argparse.Namespace) -> int:
    from .manifest import RETAG_SAFE_FIELDS, resolve_data_root, retag_from_sidecars

    fields = tuple(f.strip() for f in args.fields.split(",")) if args.fields \
        else RETAG_SAFE_FIELDS
    manifest, changes, warnings = retag_from_sidecars(
        resolve_data_root(args.data_root), fields=fields)
    manifest.save()
    for rid, field, old, new in changes:
        print(f"  {rid}: {field} {old!r} -> {new!r}")
    for rid, msg in warnings:
        print(f"  WARNING {rid}: {msg}", file=sys.stderr)
    print(f"retag: {len(changes)} change(s) across fields {list(fields)}, "
          f"{len(warnings)} warning(s)")
    return 0


def _cmd_manifest_report(args: argparse.Namespace) -> int:
    from .manifest import Manifest, manifest_report, resolve_data_root

    manifest = Manifest.for_data_root(resolve_data_root(args.data_root))
    print(manifest_report(manifest))
    return 0


def _cmd_align(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .stages.align import align, load_align_config

    summary = align(
        resolve_data_root(args.data_root),
        cfg=load_align_config(args.config),
        force=args.force,
        limit=args.limit,
        phrases=args.phrases,
        variant=args.variant,
        ids=args.ids or None,
    )
    print(f"align: {len(summary.aligned)} aligned, "
          f"{len(summary.skipped)} skipped, {len(summary.failed)} failed")
    for rid, err in summary.failed.items():
        print(f"  FAILED {rid}: {err}", file=sys.stderr)
    return 0 if not summary.failed else 1


def _cmd_quality(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .stages.phrase_quality import measure_quality

    summary = measure_quality(resolve_data_root(args.data_root), force=args.force,
                              limit=args.limit, ids=args.ids or None)
    print(f"quality: {len(summary.measured)} measured, {len(summary.skipped)} skipped, "
          f"{len(summary.failed)} failed")
    for label, err in summary.failed.items():
        print(f"  FAILED {label}: {err}", file=sys.stderr)
    return 0 if not summary.failed else 1


def _cmd_dereverb(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .stages.dereverb import dereverb_songs, load_dereverb_config

    config = load_dereverb_config(args.config)
    if args.device:
        config.device = args.device
    summary = dereverb_songs(resolve_data_root(args.data_root), config=config,
                             force=args.force, limit=args.limit, ids=args.ids or None)
    share = f"{summary.kept}/{summary.phrases}" if summary.phrases else "0/0"
    print(f"dereverb: {len(summary.processed)} de-reverbed, {len(summary.judged)} judged "
          f"(phrases kept {share}, {dict(summary.reasons)}), {len(summary.skipped)} "
          f"skipped, {len(summary.failed)} failed")
    for label, err in summary.failed.items():
        print(f"  FAILED {label}: {err}", file=sys.stderr)
    return 0 if not summary.failed else 1


def _cmd_eval_align(args: argparse.Namespace) -> int:
    from .evaluation.runner import collect_align_scores, load_song_map, run_jamendolyrics
    from .manifest import resolve_data_root

    data_root = resolve_data_root(args.data_root)
    report = run_jamendolyrics(
        args.ref_root,
        data_root,
        language=args.language,
        song_map=load_song_map(args.map) if args.map else None,
        aligner=args.aligner,
        align_scores=None if args.no_calibrate else collect_align_scores(data_root),
    )
    for line in report.summary_lines():
        print(line)
    if args.out:
        print(f"wrote {report.write(args.out)}")
    return 0 if report.n_scored else 1


def _cmd_eval_drift(args: argparse.Namespace) -> int:
    import json as _json
    from pathlib import Path

    from .evaluation.alignment import drift
    from .evaluation.runner import load_phones

    metrics = drift(load_phones(args.reference), load_phones(args.test))
    print(f"drift (reference -> test): {metrics.summary()}")
    if args.out:
        Path(args.out).write_text(_json.dumps(metrics.to_dict(), indent=2) + "\n",
                                  encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


def _cmd_score_validate(args: argparse.Namespace) -> int:
    from .score import validate_score_file

    bad = 0
    for path in args.score:
        problems = validate_score_file(path)
        if problems:
            bad += 1
            print(f"INVALID {path}:")
            for p in problems:
                print(f"  - {p}")
        else:
            print(f"ok {path}")
    return 0 if not bad else 1


def _cmd_score_from_midi(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .score import ChainG2P, EspeakG2P, LexiconG2P, MfaG2P, save_score, score_from_midi

    backends = []
    if args.lexicon:
        backends.append(LexiconG2P(path=args.lexicon))
    if args.g2p == "mfa":
        backends.append(MfaG2P(args.g2p_model, phone_set=args.phone_set))
    elif args.g2p == "espeak":
        backends.append(EspeakG2P(phone_set=args.phone_set))
    if not backends:
        print("score from-midi: need --lexicon and/or --g2p mfa|espeak", file=sys.stderr)
        return 1

    score = score_from_midi(
        args.midi,
        Path(args.lyrics).read_text(encoding="utf-8"),
        g2p=ChainG2P(*backends),
        language=args.language,
        phone_set=args.phone_set,
        track=args.track,
    )
    out = Path(args.out) if args.out else Path(args.midi).with_name("score.json")
    save_score(score, out)
    print(f"wrote {out} ({len(score.notes)} notes, bpm {score.bpm}, key {score.key})")
    return 0


def _cmd_score_segments(args: argparse.Namespace) -> int:
    import json as _json

    from .score import load_score, split_segments

    score = load_score(args.score)
    segments = split_segments(score, min_rest_sec=args.min_rest)

    if args.compare:
        from .score import plan_rerender

        edited = load_score(args.compare)
        plan = plan_rerender(score, edited, min_rest_sec=args.min_rest)
        # plan.render indexes the EDITED score's segments, not this file's: a segment
        # only needs rendering because it is new, so it may not exist in `segments` at
        # all (IndexError) or, worse, name a different phrase at the same position.
        edited_segments = split_segments(edited, min_rest_sec=args.min_rest)
        print(f"{args.score} -> {args.compare}: {plan.summary()}")
        for idx in plan.render:
            print(f"  RENDER  segment {idx}: {edited_segments[idx].text[:60]}")
        return 0

    if args.json:
        print(_json.dumps([s.model_dump() for s in segments], indent=2,
                          ensure_ascii=False))
        return 0

    print(f"{args.score}: {len(segments)} segments "
          f"(min rest {args.min_rest}s, {len(score.notes)} notes)")
    for seg in segments:
        print(f"  [{seg.index:3d}] {seg.start:7.3f}-{seg.end:7.3f}s "
              f"({seg.duration:5.2f}s, {len(seg.notes):2d} notes) "
              f"{seg.content_hash[:12]}  {seg.text[:48]}")
    return 0


def _cmd_score_to_ds(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .score import load_score
    from .score.to_ds import score_to_ds, write_ds

    score = load_score(args.score)
    segments = score_to_ds(score, mode=args.ph_num_mode, pad_sec=args.pad,
                           min_rest_sec=args.min_rest, phone_merge=args.phone_merge)
    out = Path(args.out) if args.out else Path(args.score).with_suffix(".ds")
    write_ds(segments, out)
    print(f"{args.score} -> {out}: {len(segments)} segment(s), ph_num {args.ph_num_mode}")
    print("render: variance (--predict dur pitch) then acoustic, e.g. from "
          "third_party/DiffSinger: python scripts/infer.py variance <ds> --exp <var_exp>")
    return 0


def _cmd_score_upgrade(args: argparse.Namespace) -> int:
    import json as _json
    from pathlib import Path

    from .score import SCORE_FORMAT, load_score, save_score

    for path in args.score:
        before = _json.loads(Path(path).read_text(encoding="utf-8")).get("format")
        score = load_score(path)  # upgrades in memory
        if before == SCORE_FORMAT and not args.force:
            print(f"ok {path} (already {SCORE_FORMAT})")
            continue
        save_score(score, path)
        print(f"upgraded {path}: {before} -> {SCORE_FORMAT} "
              f"({len(score.notes)} notes, ids minted)")
    return 0


def _cmd_score_phoneset(args: argparse.Namespace) -> int:
    from .score.phoneset import diff_against_mfa_dictionary, get_phone_set

    ps = get_phone_set(args.name)
    if not args.dict:
        print(f"{ps.name} ({ps.language}): {len(ps.phones)} phones")
        print(" ".join(sorted(ps.phones)))
        print(f"note: {ps.notes}")
        return 0
    diff = diff_against_mfa_dictionary(ps, args.dict)
    print(f"dictionary phones: {len(diff.dictionary_phones)}")
    if diff.missing_from_set:
        print(f"MISSING from {ps.name} (aligner output would be rejected!): "
              f"{' '.join(diff.missing_from_set)}")
    if diff.unused_by_dict:
        print(f"in {ps.name} but unused by this dictionary: {' '.join(diff.unused_by_dict)}")
    print("clean" if diff.clean else "MISMATCH — update phoneset.py and bump the version")
    return 0 if diff.clean else 1


def _cmd_dataset_build(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .stages.dataset import build, load_dataset_recipe

    summary = build(
        resolve_data_root(args.data_root),
        recipe=load_dataset_recipe(args.recipe),
        force=args.force,
    )
    print(f"dataset build: {summary.clips} clip(s) / {summary.seconds / 3600:.2f} h "
          f"from {len(summary.songs_used)} song(s) -> {summary.out_dir}")
    if summary.dropped_clips:
        print(f"  {summary.dropped_clips} clip(s) dropped (noise/too short)")
    if summary.gated_phrases:
        print(f"  phrase gate: {sum(summary.gated_phrases.values())} phrase(s), "
              f"{summary.gated_sec / 60:.1f} min left out {summary.gated_phrases}")
    for rid, reason in sorted(summary.skipped.items()):
        print(f"  SKIPPED {rid}: {reason}", file=sys.stderr)
    return 0 if summary.clips else 1


def _cmd_train(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .train.runner import (
        execute,
        load_train_config,
        plan_run,
        preflight,
        write_run_record,
    )

    cfg = load_train_config(args.train_config)
    binarize = None
    if args.skip_binarize:
        binarize = False
    elif args.force_binarize:
        binarize = True
    try:
        plan = plan_run(
            resolve_data_root(args.data_root),
            args.dataset,
            trainer=args.trainer,
            exp_name=args.exp_name,
            cfg=cfg,
            binarize=binarize,
            reset=args.reset,
            hparams=args.hparams,
        )
    except NotImplementedError as exc:
        print(f"train {args.trainer}: {exc}", file=sys.stderr)
        return 2

    problems = preflight(plan, cfg)
    print(plan.describe())
    for note in plan.notes:
        print(f"  note: {note}")
    for problem in problems:
        print(f"  BLOCKED: {problem}", file=sys.stderr)
    if problems:
        return 1
    if args.dry_run:
        print("  (dry run — nothing launched)")
        return 0

    record = write_run_record(plan, probe=not args.no_probe)
    print(f"  run record: {record}")
    return execute(plan)


def _cmd_train_status(args: argparse.Namespace) -> int:
    import json as _json

    from .train.status import collect, format_status, load_train_config

    summary = collect(args.exp, cfg=load_train_config(args.train_config),
                      audio_out=args.audio)
    if args.json:
        print(_json.dumps(summary, indent=2))
    else:
        print(format_status(summary))
    return 1 if summary.get("error") and not summary.get("step") else 0


def _cmd_lyrics(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .stages.lyrics import load_lyrics_config, run

    if args.check:
        from .stages.lyrics_check import run_check

        s = run_check(resolve_data_root(args.data_root), cfg=load_lyrics_config(args.config),
                      prefix=args.prefix, ids=args.ids or None, force=args.force,
                      report=args.report)
        look = sum(1 for r in s.checked.values() if r.flags)
        print(f"lyrics --check: {len(s.checked)} checked, {look} to look at, "
              f"{len(s.checked) - look} clean, {len(s.failed)} failed")
        if s.report:
            print(f"review: {s.report}")
        for rid, why in sorted(s.failed.items()):
            print(f"  FAILED {rid}: {why}", file=sys.stderr)
        return 1 if s.failed and not s.checked else 0

    if args.scrub:
        from .stages.lyrics import scrub

        sc = scrub(resolve_data_root(args.data_root), cfg=load_lyrics_config(args.config),
                   ids=args.ids or None, dry_run=args.dry_run)
        verb = "would be" if args.dry_run else "were"
        print(f"lyrics --scrub: {len(sc.cleaned)} transcript(s) {verb} cleaned of "
              f"hallucinations (aligned cleared: align them again), {len(sc.emptied)} "
              f"left wordless (lyrics removed)")
        return 0

    if args.resolve:
        from .stages.lyrics_resolve import run_resolve

        rs = run_resolve(resolve_data_root(args.data_root), ids=args.ids or None,
                         force=args.force)
        totals: dict[str, int] = {}
        for res in rs.resolved.values():
            for k, v in res.counts().items():
                totals[k] = totals.get(k, 0) + v
        print(f"lyrics --resolve: {len(rs.resolved)} resolved, {len(rs.failed)} failed, "
              f"{len(rs.skipped)} skipped (no asr.json, machine lyrics, or done)")
        for k in sorted(totals):
            if k != "line_kept":
                print(f"  {k}: {totals[k]}")
        for rid, why in sorted(rs.failed.items()):
            print(f"  FAILED {rid}: {why}", file=sys.stderr)
        return 1 if rs.failed and not rs.resolved else 0

    summary = run(
        resolve_data_root(args.data_root),
        cfg=load_lyrics_config(args.config),
        force=args.force,
        limit=args.limit,
        ids=args.ids or None,
    )
    print(f"lyrics: {len(summary.written)} written, {len(summary.flagged)} flagged, "
          f"{len(summary.failed)} failed, {len(summary.skipped)} skipped")
    for rid, why in sorted(summary.flagged.items()):
        print(f"  FLAG {rid}: {why}")
    for rid, why in sorted(summary.failed.items()):
        print(f"  FAILED {rid}: {why}", file=sys.stderr)
    return 1 if summary.failed and not summary.written else 0


def _cmd_transcribe(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .stages.transcribe import load_transcribe_config, run

    summary = run(
        resolve_data_root(args.data_root),
        cfg=load_transcribe_config(args.config),
        force=args.force,
        limit=args.limit,
        ids=args.ids or None,
    )
    print(f"transcribe: {len(summary.transcribed)} song(s), "
          f"{summary.notes_written} note(s), {len(summary.skipped)} skipped")
    for rid, why in sorted(summary.failed.items()):
        print(f"  FAILED {rid}: {why}", file=sys.stderr)
    return 1 if summary.failed and not summary.transcribed else 0


def _cmd_dataset_variance_config(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .stages.dataset import load_dataset_recipe, write_variance_config

    data_root = resolve_data_root(args.data_root)
    recipe = load_dataset_recipe(args.recipe) if args.recipe else None
    try:
        got = write_variance_config(
            data_root / "datasets" / args.dataset,
            predict_dur=not args.no_dur,
            predict_pitch=not args.no_pitch,
            trainer_opts=recipe.trainer_opts if recipe else None,
            force=args.force,
        )
    except (FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(f"variance-config: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {got.path}")
    print(f"  {got.speakers} speaker(s)  predict_dur={got.predict_dur}  "
          f"predict_pitch={got.predict_pitch}")
    print(f"  binary data -> {got.binary_data_dir}")
    if got.dropped_all_rest:
        print(f"  dropped {len(got.dropped_all_rest)} clip(s) the transcriber heard no "
              f"sung note in: {', '.join(got.dropped_all_rest[:8])}")
    print(f"  next: signalml train variance --dataset {args.dataset}")
    return 0


def _cmd_studio_serve(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .studio.server import serve

    serve(resolve_data_root(args.data_root), host=args.host, port=args.port,
          profile_name=args.profile, open_browser=args.open)
    return 0


_PLAN_MARK = {"clean": "cached", "dirty": "RENDER", "unknown": "?"}


def _cmd_studio_plan(args: argparse.Namespace) -> int:
    import json as _json

    from .manifest import resolve_data_root
    from .studio import build_render_plan

    try:
        plan = build_render_plan(
            resolve_data_root(args.data_root),
            args.score,
            compare=args.compare,
            voice=args.voice,
            seed=args.seed,
            profile_name=args.profile,
            min_rest_sec=args.min_rest,
        )
    except FileNotFoundError as exc:
        print(f"studio plan: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(_json.dumps(plan.model_dump(), indent=2, ensure_ascii=False))
        return 0

    head = plan.score_path
    if plan.compare_path:
        head += f" -> {plan.compare_path}"
    print(f"{head}  [{plan.audio_profile}, seed {plan.seed}, "
          f"voice {plan.voice or '(none)'}]")
    print(f"  {plan.summary()}")
    for row in plan.segments:
        origin = "" if row.reused_from is None else f"  <- old {row.reused_from}"
        print(f"  [{row.index:3d}] {row.start:7.3f}-{row.end:7.3f}s "
              f"{_PLAN_MARK[row.state]:>6}  {row.content_hash[:12]}  "
              f"{row.text[:44]}{origin}")
    if plan.dropped:
        print(f"  dropped from the old score: {plan.dropped}")
    if not plan.estimate.calibrated:
        print("  estimate: no timed renders yet — duration unknown until P8 "
              "records elapsed_sec")
    for note in plan.notes:
        print(f"  note: {note}")
    return 0


def _cmd_studio_variance(args: argparse.Namespace) -> int:
    import json as _json
    from pathlib import Path

    from .manifest import resolve_data_root
    from .studio import read_variance, write_variance
    from .synth import VarianceTrack

    data_root = resolve_data_root(args.data_root)
    if args.apply:
        try:
            track = VarianceTrack.model_validate(
                _json.loads(Path(args.apply).read_text(encoding="utf-8")))
            written = write_variance(data_root, args.key, track, notes=args.note)
        except (FileNotFoundError, ValueError) as exc:
            print(f"studio variance: {exc}", file=sys.stderr)
            return 1
        if not written.changed:
            print(f"{args.key[:16]}: curve is unchanged — no new render minted")
            return 0
        print(f"{args.key[:16]} -> {written.key[:16]}  "
              f"(variance {written.variance_sha256[:12]}, origin {track.origin})")
        print("  the original render is untouched; A/B is just playing both keys")
        return 0

    try:
        track = read_variance(data_root, args.key)
    except (FileNotFoundError, ValueError) as exc:
        print(f"studio variance: {exc}", file=sys.stderr)
        return 1
    print(_json.dumps(track.model_dump(), indent=2, ensure_ascii=False))
    return 0


def _cmd_dash(args: argparse.Namespace) -> int:
    from .dash.server import serve
    from .manifest import resolve_data_root

    serve(resolve_data_root(args.data_root), host=args.host, port=args.port,
          open_browser=not args.no_open)
    return 0


def _cmd_review_serve(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .review.server import serve

    serve(resolve_data_root(args.data_root), port=args.port, open_browser=not args.no_open,
          page=args.page)
    return 0


def _cmd_review_singers(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .review import singers

    data_root = resolve_data_root(args.data_root)
    cfg = singers.load_singers_config(args.config)
    if args.action == "embed":
        written, failed = singers.embed(data_root, cfg=cfg, ids=args.ids, force=args.force)
        for rid, why in sorted(failed.items()):
            print(f"  FAILED {rid}: {why}")
        print(f"singers embed: {len(written)} embedded, {len(failed)} failed")
        return 0
    if args.action == "match":
        report = singers.run_match(data_root, cfg)
        cal, n = report["calibration"], report["counts"]
        for k in ("same", "same_other_song", "different"):
            c = cal[k]
            if c["n"]:
                print(f"  {k:16s} n={c['n']:4d}  p5 {c['p5']:.2f}  p50 {c['p50']:.2f}  "
                      f"p95 {c['p95']:.2f}")
        print(f"singers match: {n['auto']} assigned, {n['follows']} doubles follow their part, "
              f"{n['groups_to_review']} voice(s) to review ({n['tracks_to_review']} parts), "
              f"{n['groups'] - n['groups_to_review']} group(s) without new lyrics skipped, "
              f"{n['unmatched']} too short to compare -> {data_root / singers.MATCH_FILE}")
        return 0
    manifest, changed = singers.apply(data_root, dry_run=args.dry_run)
    for rid, diff in changed:
        print(f"  {rid}: " + ", ".join(f"{k} {old!r} -> {new!r}" for k, (old, new) in diff.items()))
    if args.dry_run:
        print(f"singers apply (dry run): {len(changed)} record(s) would change")
        return 0
    manifest.save()
    print(f"singers apply: {len(changed)} record(s) updated")
    return 0


def _cmd_review_apply(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .review.identity import apply_labels

    manifest, changed = apply_labels(resolve_data_root(args.data_root), dry_run=args.dry_run)
    for rid, diff in changed:
        print(f"  {rid}: " + ", ".join(f"{k} {old!r} -> {new!r}" for k, (old, new) in diff.items()))
    if args.dry_run:
        print(f"review apply (dry run): {len(changed)} record(s) would change")
        return 0
    manifest.save()
    print(f"review apply: {len(changed)} record(s) updated")
    return 0


def _gb(nbytes: int) -> str:
    return f"{nbytes / (1 << 30):.2f} GB"


def _ship_plan_path(args: argparse.Namespace):
    """--plan wins; otherwise the plan this data root stored for --name."""
    from pathlib import Path

    from .manifest import resolve_data_root
    from .net.plan import PLAN_NAME, stage_dir

    if getattr(args, "plan", None):
        return Path(args.plan)
    return stage_dir(resolve_data_root(args.data_root), args.name) / PLAN_NAME


def _cmd_ship_plan(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .net.plan import PLAN_NAME, build_plan, stage_dir
    from .stages.dataset import load_dataset_recipe

    data_root = resolve_data_root(args.data_root)
    recipe = load_dataset_recipe(args.recipe) if args.recipe or \
        args.what not in ("dataset", "unprocessed") else None
    try:
        plan = build_plan(
            data_root,
            what=args.what,
            name=args.name,
            recipe=recipe,
            dataset_name=args.dataset_name,
            with_code=not args.no_code,
            with_features=args.with_features,
            with_raw=args.with_raw,
            prefix=args.prefix,
            allow_dirty=args.allow_dirty,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"ship plan: {exc}", file=sys.stderr)
        return 1

    kinds: dict[str, list[int]] = {}
    for item in plan.items:
        top = item.path.split("/")[0] if item.dest == "data" else "code"
        entry = kinds.setdefault(top, [0, 0])
        entry[0] += 1
        entry[1] += item.size
    print(f"plan {plan.name} ({plan.what}): {len(plan.items)} item(s), "
          f"{_gb(plan.total_bytes)}, {len(plan.song_ids)} song(s)")
    width = max((len(k) for k in kinds), default=0)
    for top, (n, size) in sorted(kinds.items(), key=lambda kv: -kv[1][1]):
        print(f"  {top.ljust(width)} {n:>6} file(s)  {_gb(size)}")
    if plan.git:
        print(f"  code         {plan.git.branch} @ {plan.git.commit[:8]}"
              f"{' (DIRTY)' if plan.git.dirty else ''}")
    for note in plan.notes:
        print(f"  NOTE: {note}")
    print(f"wrote {stage_dir(data_root, plan.name) / PLAN_NAME}")
    print(f"next: signalml ship serve --name {plan.name}")
    return 0


def _cmd_ship_serve(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .net.plan import REPO_ROOT, ShipPlan
    from .net.server import serve

    path = _ship_plan_path(args)
    if not path.exists():
        print(f"no plan at {path} — run `signalml ship plan` first", file=sys.stderr)
        return 1
    serve(ShipPlan.load(path), data_root=resolve_data_root(args.data_root),
          repo_root=REPO_ROOT, host=args.host, port=args.port, token=args.token)
    return 0


def _cmd_ship_pull(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .manifest import resolve_data_root
    from .net.client import pull

    repo_root = Path(args.repo_dir) if args.repo_dir else None
    if repo_root is None and not args.no_code:
        print("ship pull: --repo-dir is required unless --no-code "
              "(it is where the git bundle is cloned/updated)", file=sys.stderr)
        return 1
    summary = pull(args.url, data_root=resolve_data_root(args.data_root),
                   repo_root=repo_root, apply_code=not args.no_code)
    print(f"pulled {summary.plan.name}: {summary.fetched} file(s) "
          f"({_gb(summary.bytes_fetched)}), {summary.skipped} already present")
    if summary.manifest_merged:
        print(f"  manifest: {summary.manifest_merged} record(s) merged")
    if summary.code_action:
        print(f"  code: {summary.code_action}")
    for note in summary.notes:
        print(f"  NOTE: {note}")
    for path, why in sorted(summary.failed.items()):
        print(f"  FAILED {path}: {why}", file=sys.stderr)
    if summary.failed:
        print(f"{len(summary.failed)} item(s) failed — re-run the same pull command; "
              f"it resumes.", file=sys.stderr)
        return 1
    print(f"next: signalml doctor --data-root {args.data_root or '<DATA_ROOT>'}")
    return 0


def _cmd_ship_verify(args: argparse.Namespace) -> int:
    from .manifest import resolve_data_root
    from .net.plan import ShipPlan, verify

    path = _ship_plan_path(args)
    if not path.exists():
        print(f"no plan at {path}", file=sys.stderr)
        return 1
    plan = ShipPlan.load(path)
    result = verify(plan, data_root=resolve_data_root(args.data_root),
                    repo_root=args.repo_dir)
    print(f"verify {plan.name}: {len(result.ok)} ok, {len(result.missing)} missing, "
          f"{len(result.corrupt)} corrupt, {len(result.skipped)} skipped")
    for path_ in result.missing[:20]:
        print(f"  MISSING {path_}", file=sys.stderr)
    for path_ in result.corrupt[:20]:
        print(f"  CORRUPT {path_}", file=sys.stderr)
    if not result.clean:
        print("re-run `signalml ship pull` with the sender serving; it re-fetches "
              "only what does not match.", file=sys.stderr)
        return 1
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    from .doctor import format_report, has_failures, run_checks
    from .net.plan import ShipPlan

    need = 0
    if args.plan:
        need = ShipPlan.load(args.plan).total_bytes
    checks = run_checks(data_root=args.data_root, need_bytes=need,
                        with_mfa=args.check_mfa)
    print(format_report(checks))
    return 1 if has_failures(checks) else 0


def _cmd_sing(args: argparse.Namespace) -> int:
    from .synth.backend import make_backend
    from .synth.mixdown import MixConfig
    from .synth.sing import SingError, sing

    try:
        backend = make_backend(args.backend)
        result = sing(
            args.score,
            args.voice,
            backend=backend,
            backing_path=args.backing,
            out_path=args.out,
            data_root=args.data_root,
            profile_name=args.profile,
            seed=args.seed,
            min_rest_sec=args.min_rest,
            mix=MixConfig(
                vocal_lufs=args.vocal_lufs,
                backing_offset_db=args.backing_offset_db,
                length=args.length,
            ),
            force=args.force,
        )
    except (SingError, KeyError, ValueError, OSError) as exc:
        print(f"sing: {exc}", file=sys.stderr)
        return 1

    if result.is_stub:
        print(f"WARNING: the {result.backend_id} backend is a placeholder - this audio is test "
              f"tones, not singing. A real checkpoint plugs in via synth.backend.BACKENDS.",
              file=sys.stderr)
    for note in result.mix.notes:
        print(f"note: {note}", file=sys.stderr)
    print(f"sing: {len(result.segments)} segment(s), {result.n_cached} cached; "
          f"{result.duration_sec:.2f}s mono @ {result.sample_rate} Hz "
          f"[profile {result.audio_profile}, seed {result.seed}] -> {result.out_path}")
    return 0


def _add_stub(subparsers: argparse._SubParsersAction, name: str) -> None:
    phase, desc = STAGES[name]
    p = subparsers.add_parser(name, help=f"[{phase}] {desc}")
    p.set_defaults(func=lambda _args, _n=name, _p=phase, _d=desc: _stub(_n, _p, _d))


def _stub(name: str, phase: str, desc: str) -> int:
    print(f"signalml {name}: not implemented yet ({desc}). "
          f"Lands in Migration Plan {phase} - see docs/MIGRATION_PLAN.md.")
    return 2


def main(argv: list[str] | None = None) -> int:
    from .score.segment import DEFAULT_MIN_REST_SEC
    from .synth.backend import BACKENDS
    from .synth.mixdown import DEFAULT_BACKING_OFFSET_DB, DEFAULT_VOCAL_LUFS

    # IPA phones must survive Windows' legacy cp1252 console (score/phoneset output)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        prog="signalml",
        description="Parametric singing/audio synthesis pipeline.",
    )
    subparsers = parser.add_subparsers(dest="stage", required=True)

    # manifest scan
    manifest_p = subparsers.add_parser("manifest", help="[P1] manifest utilities")
    manifest_sub = manifest_p.add_subparsers(dest="command", required=True)
    scan_p = manifest_sub.add_parser(
        "scan", help="backfill manifest records for audio already under DATA_ROOT"
    )
    scan_p.add_argument("--data-root", default=None,
                        help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    scan_p.add_argument("--path", default="raw", help="subpath to scan (default: raw)")
    scan_p.add_argument("--language", default=None, help="tag new records, e.g. en/ga/gd (Q13)")
    scan_p.add_argument("--gender", default=None, choices=["F", "M"], help="tag new records")
    scan_p.add_argument("--singer", default=None, help="tag new records")
    scan_p.add_argument("--source-quality", default=None, choices=["studio", "separated"],
                        help="tag new records: studio stems vs to-be-Demucs'd mixes")
    scan_p.add_argument("--corpus", default=None,
                        help="corpus slug for new records (e.g. own, medleydb) — "
                             "dataset recipes scope training runs by corpus")
    scan_p.set_defaults(func=_cmd_manifest_scan)
    report_p = manifest_sub.add_parser(
        "report", help="corpus census: singers/hours/languages/lyrics coverage/status"
    )
    report_p.add_argument("--data-root", default=None,
                          help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    report_p.set_defaults(func=_cmd_manifest_report)
    import_p = manifest_sub.add_parser(
        "import-stems",
        help="onboard pre-separated song folders (vocals.wav) without Demucs",
    )
    import_p.add_argument("--data-root", default=None,
                          help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    import_p.add_argument("--path", required=True,
                          help="subpath with one-song-per-folder stems, e.g. RAW/legacy_stems")
    import_p.add_argument("--language", default=None, help="tag new records")
    import_p.add_argument("--gender", default=None, choices=["F", "M"])
    import_p.add_argument("--source-quality", default="separated",
                          choices=["studio", "separated"],
                          help="studio = real dry stems (also defaults processing=dry)")
    import_p.add_argument("--corpus", default=None, help="corpus slug for new records")
    import_p.set_defaults(func=_cmd_manifest_import_stems)
    batch_p = manifest_sub.add_parser(
        "import-batch",
        help="import a hand-curated <src>/<singer>/<song>/{audio,lyrics .txt} folder",
    )
    batch_p.add_argument("--src", required=True, help="folder with one subfolder per singer")
    batch_p.add_argument("--batch", required=True, help="lands in RAW/<batch>/")
    batch_p.add_argument("--genre", default=None, help="GENRE tag for every song")
    batch_p.add_argument("--processing", default=None, choices=["dry", "produced", "heavy"],
                         help="PROCESSING tag for every song")
    batch_p.add_argument("--license", action="append", default=None, metavar="SINGER=NOTE",
                         help="licence note for one singer (repeatable)")
    batch_p.add_argument("--language", default="en")
    batch_p.add_argument("--gender", default="F", choices=["F", "M"])
    batch_p.add_argument("--data-root", default=None,
                         help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    batch_p.set_defaults(func=_cmd_manifest_import_batch)
    retag_p = manifest_sub.add_parser(
        "retag", help="refresh tag fields on existing records from META.txt sidecars"
    )
    retag_p.add_argument("--data-root", default=None,
                         help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    retag_p.add_argument("--fields", default=None,
                         help="comma list (default: processing,domain,genre — singer/"
                              "song excluded so manifest fixes aren't clobbered)")
    retag_p.set_defaults(func=_cmd_manifest_retag)
    mdb_p = manifest_sub.add_parser(
        "import-medleydb",
        help="onboard MedleyDB vocal stems using its per-stem instrument taxonomy",
    )
    mdb_p.add_argument("--data-root", default=None,
                       help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    mdb_p.add_argument("--metadata-dir", default=None,
                       help="MedleyDB *_METADATA.yaml folder "
                            "(default: <data-root>/medleydb/Metadata)")
    mdb_p.add_argument("--audio-root", action="append", default=None,
                       help="folder holding MedleyDB track directories; repeatable "
                            "(default: auto-discover under the data root)")
    mdb_p.add_argument("--instruments", default="female singer",
                       help="comma list of MedleyDB vocal instrument labels to import "
                            "(default: 'female singer'; also known: male singer, "
                            "male rapper, male speaker)")
    mdb_p.add_argument("--level", default="stem", choices=["stem", "raw"],
                       help="stem = engineer's processed submix (processing=produced); "
                            "raw = untouched mic/DI feed, one record per take "
                            "(processing=dry)")
    mdb_p.add_argument("--melody-only", action="store_true",
                       help="only stems tagged component: melody (lead vocal; drops "
                            "harmony/double stems)")
    mdb_p.add_argument("--exclude-bleed", action="store_true",
                       help="skip tracks flagged has_bleed: yes (other sources leak "
                            "into the vocal stem)")
    mdb_p.add_argument("--allow-mixed", action="store_true",
                       help="take stems whose instrument list names more than one "
                            "source (e.g. [male singer, vocalists]) — the vocal is "
                            "not isolated in those")
    mdb_p.add_argument("--language", default="en",
                       help="tag new records (override per track in the overrides file)")
    mdb_p.add_argument("--overrides", default=None,
                       help="YAML of per-track/per-stem singer/gender/language/exclude "
                            "fixes, e.g. configs/medleydb_overrides.yaml")
    mdb_p.add_argument("--dry-run", action="store_true",
                       help="report what would be imported; copy and write nothing")
    mdb_p.set_defaults(func=_cmd_manifest_import_medleydb)

    vs_p = manifest_sub.add_parser(
        "import-vocalset",
        help="onboard VocalSet a cappella technique recordings (CC BY 4.0)",
    )
    vs_p.add_argument("--data-root", default=None,
                      help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    vs_p.add_argument("--path", default=None,
                      help="extracted VocalSet folder (default: <data-root>/vocalset)")
    vs_p.add_argument("--genders", default="F",
                      help="comma list F,M — gender comes from the filename's singer "
                           "id (default: F)")
    vs_p.add_argument("--contexts", default=None,
                      help="comma list: scales,arpeggios,long_tones,excerpts "
                           "(default: all)")
    vs_p.add_argument("--techniques", default=None,
                      help="comma list of techniques, e.g. straight,vibrato,belt "
                           "(default: all)")
    vs_p.add_argument("--language", default=None,
                      help="normally left null: VocalSet is sung on vowels, not words")
    vs_p.add_argument("--limit", type=int, default=None,
                      help="import at most N files (smoke tests)")
    vs_p.add_argument("--dry-run", action="store_true",
                      help="report the census; copy and write nothing")
    vs_p.set_defaults(func=_cmd_manifest_import_vocalset)

    gts_p = manifest_sub.add_parser(
        "import-gtsinger",
        help="onboard GTSinger's English singing takes with their manual phoneme "
             "alignments (CC BY-NC-SA 4.0)")
    gts_p.add_argument("--data-root", default=None,
                       help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    gts_p.add_argument("--path", required=True,
                       help="downloaded GTSinger folder (holds English/<singer>/...)")
    gts_p.add_argument("--genders", default="F",
                       help="comma list F,M - from the voice part in the singer folder "
                            "(Alto/Soprano = F, Tenor/Bass = M; default: F)")
    gts_p.add_argument("--language", default="English",
                       help="GTSinger language folder (English default; French, German, "
                            "... keep MFA IPA phones; Chinese pinyin stays native)")
    gts_p.add_argument("--limit", type=int, default=None,
                       help="import at most N takes (smoke tests)")
    gts_p.add_argument("--dry-run", action="store_true",
                       help="report the takes found; write nothing")
    gts_p.set_defaults(func=_cmd_manifest_import_gtsinger)

    csd_p = manifest_sub.add_parser(
        "import-csd",
        help="onboard CSD (Children's Song Dataset) a cappella songs with their lyrics "
             "(CC BY-NC-SA 4.0)")
    csd_p.add_argument("--data-root", default=None,
                       help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    csd_p.add_argument("--path", required=True,
                       help="extracted CSD folder (holds english/{wav,lyric}/)")
    csd_p.add_argument("--language", default="english", help="english (default) or korean")
    csd_p.add_argument("--limit", type=int, default=None,
                       help="import at most N recordings (smoke tests)")
    csd_p.set_defaults(func=_cmd_manifest_import_csd)
    for name, help_text, path_help in (
        ("ravdess", "onboard RAVDESS sung statements (23 actors, M/F), one take per "
                    "actor x emotion x intensity, lyrics from the file codes",
         "extracted Audio_Song_Actors_01-24.zip (holds Actor_NN/)"),
        ("vocadito", "onboard vocadito solo-singing excerpts with lyrics, note and F0 "
                     "annotations (device recordings: source_quality unset)",
         "extracted vocadito.zip (holds vocadito_metadata.csv, Audio/, Annotations/)"),
        ("m4singer", "onboard M4Singer (Mandarin, 20 singers M/F); its pinyin phone + "
                     "note alignment is kept as align/phones.native.json, not converted",
         "extracted m4singer.zip (the folder holding meta.json and Singer#Song/)"),
    ):
        ac_p = manifest_sub.add_parser(f"import-{name}", help=help_text)
        ac_p.add_argument("--data-root", default=None,
                          help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
        ac_p.add_argument("--path", required=True, help=path_help)
        if name in ("ravdess", "m4singer"):
            ac_p.add_argument("--genders", default="F,M",
                              help="comma list F,M (default both)")
        else:
            ac_p.add_argument("--languages", default="en",
                              help="comma list of ISO codes to import (default en)")
        ac_p.add_argument("--limit", type=int, default=None,
                          help="import at most N takes (smoke tests)")
        ac_p.add_argument("--dry-run", action="store_true",
                          help="report the takes found; write nothing")
        ac_p.set_defaults(func=_cmd_manifest_import_acapella, corpus_name=name)
    nus_p = manifest_sub.add_parser(
        "import-nus48e",
        help="onboard NUS-48E: 12 singers' sung AND read lyrics with manual phone labels "
             "(read takes as domain=spoken, linked to their sung partner)")
    nus_p.add_argument("--data-root", default=None,
                       help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    nus_p.add_argument("--path", required=True,
                       help="extracted nus-smc-corpus_48/ (holds <SINGER>/{sing,read}/)")
    nus_p.add_argument("--parts", default="sing,read",
                       help="comma list: sing, read (default both)")
    nus_p.add_argument("--limit", type=int, default=None,
                       help="import at most N takes (smoke tests)")
    nus_p.add_argument("--dry-run", action="store_true",
                       help="report the takes found; write nothing")
    nus_p.set_defaults(func=_cmd_manifest_import_nus48e)
    mt_p = manifest_sub.add_parser(
        "import-multitrack",
        help="import the vocal tracks of raw studio multitrack sessions (one folder "
             "per song); drop decisions are rule-based and written to a report")
    mt_p.add_argument("--data-root", default=None,
                      help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    mt_p.add_argument("--path", required=True, help="folder holding the song folders")
    mt_p.add_argument("--batch", default=None,
                      help="RAW/<batch> name for the copies (default: the folder's name)")
    mt_p.add_argument("--dry-run", action="store_true",
                      help="plan and write the report, copy nothing")
    mt_p.add_argument("--replan", action="store_true",
                      help="re-analyse every folder, not only those new since the last "
                           "report (after changing the rules or the folders)")
    mt_p.set_defaults(func=_cmd_manifest_import_multitrack)
    corpus_p = manifest_sub.add_parser(
        "set-corpus", help="backfill meta.corpus on existing records"
    )
    corpus_p.add_argument("name", help="corpus slug, e.g. own")
    corpus_p.add_argument("--data-root", default=None,
                          help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    corpus_p.add_argument("--ids", default=None,
                          help="comma list of record ids (default: every record)")
    corpus_p.add_argument("--force", action="store_true",
                          help="also overwrite records that already name a corpus")
    corpus_p.set_defaults(func=_cmd_manifest_set_corpus)

    # acquire
    acquire_p = subparsers.add_parser("acquire", help="[P1] download audio via yt-dlp")
    acquire_p.add_argument("url", nargs="*", help="URLs to download")
    acquire_p.add_argument("--urls", default=None, help="file with one URL per line")
    acquire_p.add_argument("--data-root", default=None,
                           help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    acquire_p.add_argument("--language", default=None, help="tag new records, e.g. en/ga/gd")
    acquire_p.set_defaults(func=_cmd_acquire)

    # harvest - curated channels: plan (metadata) -> manual download -> inbox
    harvest_p = subparsers.add_parser(
        "harvest", help="[P1] plan a channel harvest; ingest hand-downloaded audio")
    harvest_sub = harvest_p.add_subparsers(dest="harvest_cmd", required=True)
    hplan_p = harvest_sub.add_parser(
        "plan", help="list a channel (metadata only) and pick solo acoustic/live songs")
    hplan_p.add_argument("--channel", required=True, help="YouTube channel URL")
    hplan_p.add_argument("--singer", required=True, help="singer tag (lowercase name)")
    hplan_p.add_argument("--cap", type=int, default=25,
                         help="max songs for this singer (default 25 - one voice must not "
                              "dominate the timbre space)")
    hplan_p.add_argument("--versions", type=int, default=1,
                         help="max versions of one song (default 1)")
    hplan_p.add_argument("--prefer", action="append", default=None,
                         help="regex ranked above everything else, e.g. a channel's own "
                              "session-series name (repeatable)")
    hplan_p.add_argument("--license", default=None,
                         help="licence note recorded as license_note")
    hplan_p.add_argument("--gender", default="F", choices=["F", "M"])
    hplan_p.add_argument("--out", default=None,
                         help="plan/checklist dir (default: DATA_ROOT/acquire_lists)")
    hplan_p.add_argument("--data-root", default=None,
                         help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    hplan_p.set_defaults(func=_cmd_harvest_plan)
    hinbox_p = harvest_sub.add_parser(
        "inbox", help="match hand-downloaded files to plans, place them, add to manifest")
    hinbox_p.add_argument("--inbox", required=True, help="folder the downloads land in")
    hinbox_p.add_argument("--plan", action="append", default=None,
                          help="plan .json (repeatable; default: every plan in "
                               "DATA_ROOT/acquire_lists)")
    hinbox_p.add_argument("--batch", default="harvest",
                          help="RAW/<batch>/ folder for placed songs (default: harvest)")
    hinbox_p.add_argument("--data-root", default=None,
                          help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    hinbox_p.set_defaults(func=_cmd_harvest_inbox)
    hfetch_p = harvest_sub.add_parser(
        "fetch", help="one folder per URL for a singer: audio + empty lyrics.txt to paste into")
    hfetch_p.add_argument("--singer", required=True, help="singer name (folder name)")
    hfetch_p.add_argument("url", nargs="*", help="song URLs")
    hfetch_p.add_argument("--urls", default=None, help="file with one URL per line")
    hfetch_p.add_argument("--out", required=True, help="batch folder, e.g. 'D:\\batch_01'")
    hfetch_p.set_defaults(func=_cmd_harvest_fetch)

    # separate
    separate_p = subparsers.add_parser("separate", help="[P2] Demucs stem separation")
    separate_p.add_argument("--data-root", default=None,
                            help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    separate_p.add_argument("--config", default=None, help="separate.yaml override path")
    separate_p.add_argument("--model", default=None, help="demucs model (default from config)")
    separate_p.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"])
    separate_p.add_argument("--force", action="store_true", help="re-separate finished songs")
    separate_p.add_argument("--limit", type=int, default=None, help="max songs this run")
    separate_p.set_defaults(func=_cmd_separate)

    # clean
    clean_p = subparsers.add_parser("clean", help="[P3] resample/normalize/filter stems")
    clean_p.add_argument("--data-root", default=None,
                         help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    clean_p.add_argument("--config", default=None, help="clean.yaml override path")
    clean_p.add_argument("--profile", default=None,
                         help="audio profile (default: $SIGNALML_AUDIO_PROFILE or yaml default)")
    clean_p.add_argument("--force", action="store_true", help="re-clean finished songs")
    clean_p.add_argument("--limit", type=int, default=None, help="max songs this run")
    clean_p.set_defaults(func=_cmd_clean)

    # features
    features_p = subparsers.add_parser("features", help="[P4] mel/F0/BPM/key extraction")
    features_p.add_argument("--data-root", default=None,
                            help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    features_p.add_argument("--config", default=None, help="features.yaml override path")
    features_p.add_argument("--profile", default=None,
                            help="audio profile (default: $SIGNALML_AUDIO_PROFILE or yaml default)")
    features_p.add_argument("--f0-method", default=None,
                            choices=["pyin", "torchcrepe", "rmvpe"])
    features_p.add_argument("--force", action="store_true", help="re-extract finished songs")
    features_p.add_argument("--limit", type=int, default=None, help="max songs this run")
    features_p.set_defaults(func=_cmd_features)

    # align
    align_p = subparsers.add_parser("align", help="[P5] MFA alignment -> align/phones.json")
    align_p.add_argument("--data-root", default=None,
                         help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    align_p.add_argument("--config", default=None, help="align.yaml override path")
    align_p.add_argument("--force", action="store_true", help="re-align finished songs")
    align_p.add_argument("--limit", type=int, default=None, help="max songs this run")
    align_p.add_argument("--phrases", action="store_true",
                         help="align phrase by phrase, anchored on Whisper word times "
                              "(needs lyrics/asr.json); writes align/utterances.json")
    align_p.add_argument("--variant", default=None,
                         help="write align/phones.<variant>.json beside the canonical "
                              "alignment instead of replacing it (manifest untouched)")
    align_p.add_argument("--ids", nargs="*", default=None, help="only these song ids")
    align_p.set_defaults(func=_cmd_align)

    # quality (per-phrase audio quality for the dataset's phrase gate)
    quality_p = subparsers.add_parser(
        "quality", help="[P5] per-phrase audio quality (HNR...) -> align/quality*.json")
    quality_p.add_argument("--data-root", default=None,
                           help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    quality_p.add_argument("--force", action="store_true",
                           help="re-measure phrases that already have a current file")
    quality_p.add_argument("--limit", type=int, default=None, help="max files this run")
    quality_p.add_argument("--ids", nargs="*", default=None, help="only these song ids")
    quality_p.set_defaults(func=_cmd_quality)

    # dereverb (S4b: de-reverbed copy of separated vocals + per-phrase verdicts)
    dereverb_p = subparsers.add_parser(
        "dereverb", help="[S4b] de-reverb separated vocals -> clean/vocals.dereverb.wav "
                         "+ per-phrase keep/revert verdicts (align/dereverb*.json)")
    dereverb_p.add_argument("--data-root", default=None,
                            help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    dereverb_p.add_argument("--config", default=None, help="defaults to configs/dereverb.yaml")
    dereverb_p.add_argument("--device", default=None, help="override: auto | cuda | cpu")
    dereverb_p.add_argument("--force", action="store_true",
                            help="redo audio and verdicts even when current")
    dereverb_p.add_argument("--limit", type=int, default=None,
                            help="max songs to (re)make audio for this run")
    dereverb_p.add_argument("--ids", nargs="*", default=None, help="only these song ids")
    dereverb_p.set_defaults(func=_cmd_dereverb)

    # eval (P5.4 aligner comparison — docs/notes/aligner_eval.md)
    eval_p = subparsers.add_parser("eval", help="[P5] measure alignment against ground truth")
    eval_sub = eval_p.add_subparsers(dest="command", required=True)
    ea_p = eval_sub.add_parser(
        "align", help="score alignments against a reference set (word onsets)"
    )
    ea_p.add_argument("--ref-root", required=True,
                      help="JamendoLyrics checkout root (contains JamendoLyrics.csv)")
    ea_p.add_argument("--data-root", default=None,
                      help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    ea_p.add_argument("--language", default="English",
                      help="reference-set language to score ('' for all; default: English)")
    ea_p.add_argument("--map", default=None,
                      help="CSV 'ref,song_id' if reference names differ from manifest ids")
    ea_p.add_argument("--aligner", default="mfa",
                      help="label recorded in the report (mfa/sofa/...)")
    ea_p.add_argument("--no-calibrate", action="store_true",
                      help="skip the quality.align_score correlation")
    ea_p.add_argument("--out", default=None, help="write the JSON report here")
    ea_p.set_defaults(func=_cmd_eval_align)
    ed_p = eval_sub.add_parser(
        "drift", help="separation-drift ablation between two phones.json"
    )
    ed_p.add_argument("reference", help="phones.json from the cleaner audio (e.g. isolated stem)")
    ed_p.add_argument("test", help="phones.json from the separated vocal")
    ed_p.add_argument("--out", default=None, help="write the JSON metrics here")
    ed_p.set_defaults(func=_cmd_eval_drift)

    # score
    score_p = subparsers.add_parser("score", help="[P6] score JSON tools")
    score_sub = score_p.add_subparsers(dest="command", required=True)
    validate_p = score_sub.add_parser("validate", help="validate score.json files")
    validate_p.add_argument("score", nargs="+", help="score.json path(s)")
    validate_p.set_defaults(func=_cmd_score_validate)
    from_midi_p = score_sub.add_parser(
        "from-midi", help="MIDI + syllabified lyrics -> score.json"
    )
    from_midi_p.add_argument("midi", help="MIDI file (monophonic melody track)")
    from_midi_p.add_argument("--lyrics", required=True,
                             help="lyrics text file (hyphenate syllables; '-' = melisma)")
    from_midi_p.add_argument("--out", default=None, help="output path (default: score.json)")
    from_midi_p.add_argument("--lexicon", default=None,
                             help="JSON lexicon path (checked before --g2p backend)")
    from_midi_p.add_argument("--g2p", default="mfa", choices=["mfa", "espeak", "none"],
                             help="automatic G2P backend (default: mfa)")
    from_midi_p.add_argument("--g2p-model", default="english_us_mfa",
                             help="MFA G2P model name (default: english_us_mfa)")
    from_midi_p.add_argument("--language", default="en")
    from_midi_p.add_argument("--phone-set", default="mfa_ipa/en_v1")
    from_midi_p.add_argument("--track", type=int, default=None,
                             help="melody track index (default: first with notes)")
    from_midi_p.set_defaults(func=_cmd_score_from_midi)
    segments_p = score_sub.add_parser(
        "segments", help="split a score into phrase segments (the render/edit unit, D12)"
    )
    segments_p.add_argument("score", help="score.json path")
    segments_p.add_argument("--min-rest", type=float, default=DEFAULT_MIN_REST_SEC,
                            help=f"rest length that opens a new phrase "
                                 f"(default: {DEFAULT_MIN_REST_SEC}s)")
    segments_p.add_argument("--json", action="store_true", help="emit segments as JSON")
    segments_p.add_argument("--compare", default=None, metavar="EDITED.json",
                            help="an edited score: report what would need re-rendering")
    segments_p.set_defaults(func=_cmd_score_segments)
    to_ds_p = score_sub.add_parser(
        "to-ds", help="score.json -> DiffSinger .ds (variance + acoustic inference input)")
    to_ds_p.add_argument("score", help="score.json path")
    to_ds_p.add_argument("-o", "--out", default=None, help="output .ds (default: beside)")
    to_ds_p.add_argument("--ph-num-mode", default="vowel_onset",
                         choices=["vowel_onset", "syllable"],
                         help="phone grouping; must match the variance dataset's "
                              "segmentation.ph_num_mode (default: vowel_onset)")
    to_ds_p.add_argument("--pad", type=float, default=0.5,
                         help="rest before/after each phrase in seconds (default 0.5)")
    to_ds_p.add_argument("--min-rest", type=float, default=DEFAULT_MIN_REST_SEC,
                         help=f"rest length that opens a new phrase "
                              f"(default: {DEFAULT_MIN_REST_SEC}s)")
    to_ds_p.add_argument("--phone-merge", default="none", choices=["none", "consonant_core"],
                         help="fold phoneme variants like the training data "
                              "(segmentation.phone_merge); consonant_core also helps "
                              "a model that rarely saw aspirated/dialect stops")
    to_ds_p.set_defaults(func=_cmd_score_to_ds)
    upgrade_p = score_sub.add_parser(
        "upgrade", help="rewrite score.json at the current format (mints note ids)"
    )
    upgrade_p.add_argument("score", nargs="+", help="score.json path(s), edited in place")
    upgrade_p.add_argument("--force", action="store_true",
                           help="rewrite even if already at the current format")
    upgrade_p.set_defaults(func=_cmd_score_upgrade)
    phoneset_p = score_sub.add_parser(
        "phoneset", help="show a phone set / diff it against an MFA dictionary"
    )
    phoneset_p.add_argument("--name", default="mfa_ipa/en_v1")
    phoneset_p.add_argument("--dict", default=None,
                            help="installed MFA .dict file to verify against")
    phoneset_p.set_defaults(func=_cmd_score_phoneset)

    # dataset
    dataset_p = subparsers.add_parser("dataset", help="[P7] build training datasets")
    dataset_sub = dataset_p.add_subparsers(dest="command", required=True)
    build_p = dataset_sub.add_parser(
        "build", help="manifest query -> vendored-trainer raw dataset + card"
    )
    build_p.add_argument("--data-root", default=None,
                         help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    build_p.add_argument("--recipe", default=None,
                         help="recipe yaml (default: configs/dataset.yaml)")
    build_p.add_argument("--force", action="store_true",
                         help="rebuild an existing dataset directory")
    build_p.set_defaults(func=_cmd_dataset_build)

    var_p = dataset_sub.add_parser(
        "variance-config",
        help="write config_variance.yaml beside a built acoustic dataset (D1)")
    var_p.add_argument("--dataset", required=True, help="datasets/<name>/ to extend")
    var_p.add_argument("--data-root", default=None,
                       help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    var_p.add_argument("--recipe", default=None,
                       help="recipe yaml whose trainer_opts size the run "
                            "(default: the vendored config's own values)")
    var_p.add_argument("--no-pitch", action="store_true",
                       help="duration prediction only — no note_seq/note_dur needed")
    var_p.add_argument("--no-dur", action="store_true",
                       help="pitch prediction only")
    var_p.add_argument("--force", action="store_true",
                       help="overwrite an existing config_variance.yaml")
    var_p.set_defaults(func=_cmd_dataset_variance_config)

    # train — wrap the vendored DiffSinger scripts (P7.3)
    train_p = subparsers.add_parser(
        "train", help="[P7] train acoustic/variance/vocoder models")
    train_sub = train_p.add_subparsers(dest="trainer", required=True)
    for trainer, blurb in (
        ("acoustic", "phonemes + durations -> mel (the singing model)"),
        ("variance", "durations + pitch (blocked on D1 note labels)"),
        ("vocoder", "own NSF-HiFiGAN-class vocoder (blocked on P7.4 vendoring)"),
    ):
        tp = train_sub.add_parser(trainer, help=blurb)
        tp.add_argument("--dataset", required=True,
                        help="datasets/<name>/ built by `signalml dataset build`")
        tp.add_argument("--data-root", default=None,
                        help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
        tp.add_argument("--exp-name", default=None,
                        help="trainer experiment name (default: the dataset name)")
        tp.add_argument("--train-config", default=None,
                        help="trainer wiring yaml (default: configs/train.yaml)")
        tp.add_argument("--skip-binarize", action="store_true",
                        help="never binarize, even when binary data is missing")
        tp.add_argument("--force-binarize", action="store_true",
                        help="binarize again even if binary data exists")
        tp.add_argument("--reset", action="store_true",
                        help="pass --reset: ignore the saved config in checkpoints/")
        tp.add_argument("--hparams", default=None,
                        help="passthrough hparams override, e.g. 'max_batch_size=32'")
        tp.add_argument("--dry-run", action="store_true",
                        help="preflight and print the commands, launch nothing")
        tp.add_argument("--no-probe", action="store_true",
                        help="skip the trainer-venv torch/CUDA probe in the run record")
        tp.set_defaults(func=_cmd_train, trainer=trainer)

    status_p = train_sub.add_parser(
        "status", help="steps, losses, best-validation step and checkpoints on disk")
    status_p.add_argument("--exp", required=True,
                          help="experiment name (the dataset name, unless --exp-name "
                               "was passed to the run)")
    status_p.add_argument("--train-config", default=None,
                          help="trainer wiring yaml (default: configs/train.yaml)")
    status_p.add_argument("--audio", default=None,
                          help="directory to write the newest validation audio into")
    status_p.add_argument("--json", action="store_true",
                          help="emit the full summary as JSON")
    status_p.set_defaults(func=_cmd_train_status)

    # lyrics - S5a machine lyrics (Q14)
    ly_p = subparsers.add_parser(
        "lyrics", help="[P5a] Whisper lyrics for cleaned songs that have none")
    ly_p.add_argument("--data-root", default=None,
                      help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    ly_p.add_argument("--config", default=None,
                      help="backend wiring yaml (default: configs/lyrics.yaml)")
    ly_p.add_argument("--force", action="store_true",
                      help="redo MACHINE lyrics (hand-written ones are never replaced)")
    ly_p.add_argument("--limit", type=int, default=None, help="stop after this many songs")
    ly_p.add_argument("--ids", nargs="*", default=None,
                      help="explicit song ids instead of a manifest query")
    ly_p.add_argument("--check", action="store_true",
                      help="compare HUMAN lyrics with what is sung and write a review file "
                           "of departures (repeats, ad-libs, skipped lines); lyrics untouched")
    ly_p.add_argument("--scrub", action="store_true",
                      help="drop Whisper hallucinations ('you', 'Thank you.') from machine "
                           "lyrics written before the filter; clears `aligned` on changed songs")
    ly_p.add_argument("--dry-run", action="store_true", help="--scrub: count, change nothing")
    ly_p.add_argument("--resolve", action="store_true",
                      help="decide per (parenthesised) group and per unheard line what "
                           "was sung, from lyrics/asr.json; writes lyrics/resolved.txt "
                           "for align (the human file is untouched)")
    ly_p.add_argument("--prefix", default=None,
                      help="--check: only songs under this DATA_ROOT path, e.g. RAW/<batch>")
    ly_p.add_argument("--report", default=None,
                      help="--check: review file path (default DATA_ROOT/review/...)")
    ly_p.set_defaults(func=_cmd_lyrics)

    # transcribe — S5b note labels (D1)
    tr_p = subparsers.add_parser(
        "transcribe", help="[P5b] note labels for the variance model (D1)")
    tr_p.add_argument("--data-root", default=None,
                      help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    tr_p.add_argument("--config", default=None,
                      help="transcriber wiring yaml (default: configs/transcribe.yaml)")
    tr_p.add_argument("--force", action="store_true",
                      help="re-transcribe songs that already have notes")
    tr_p.add_argument("--limit", type=int, default=None,
                      help="stop after this many songs (bake-off sampling)")
    tr_p.add_argument("--ids", nargs="*", default=None,
                      help="explicit song ids instead of a manifest query")
    tr_p.set_defaults(func=_cmd_transcribe)

    # dash
    dash_p = subparsers.add_parser("dash", help="live pipeline monitoring dashboard")
    dash_p.add_argument("--data-root", default=None,
                        help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    dash_p.add_argument("--host", default="127.0.0.1")
    dash_p.add_argument("--port", type=int, default=8765)
    dash_p.add_argument("--no-open", action="store_true",
                        help="don't open the browser automatically")
    dash_p.set_defaults(func=_cmd_dash)

    review_p = subparsers.add_parser(
        "review", help="local pages for the human checks the pipeline cannot make itself")
    review_sub = review_p.add_subparsers(dest="command", required=True)
    rv_serve = review_sub.add_parser(
        "serve", help="identity review: gender/singer/flags for main vocal tracks")
    rv_serve.add_argument("--data-root", default=None,
                          help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    rv_serve.add_argument("--port", type=int, default=8775)
    rv_serve.add_argument("--no-open", action="store_true",
                          help="don't open the browser automatically")
    rv_serve.add_argument("--page", choices=["identity", "singers"], default="identity",
                          help="page to open: identity (main vocals) or singers (backing)")
    rv_serve.set_defaults(func=_cmd_review_serve)
    rv_apply = review_sub.add_parser(
        "apply", help="write the review answers into the manifest (gender, singer, "
                      "language, excluded)")
    rv_apply.add_argument("--data-root", default=None,
                          help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    rv_apply.add_argument("--dry-run", action="store_true", help="list changes, write nothing")
    rv_apply.set_defaults(func=_cmd_review_apply)
    rv_singers = review_sub.add_parser(
        "singers", help="who sings the backing parts: voice embeddings (embed), grouping "
                        "against the named singers (match), write the answers (apply)")
    rv_singers.add_argument("action", choices=["embed", "match", "apply"])
    rv_singers.add_argument("--data-root", default=None,
                            help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    rv_singers.add_argument("--config", default=None,
                            help="singers config (default configs/singers.yaml)")
    rv_singers.add_argument("--ids", nargs="+", default=None, help="embed: only these records")
    rv_singers.add_argument("--force", action="store_true", help="embed: redo existing ones")
    rv_singers.add_argument("--dry-run", action="store_true",
                            help="apply: list changes, write nothing")
    rv_singers.set_defaults(func=_cmd_review_singers)

    # ship — LAN transfer of a corpus selection + the code that produced it
    # studio (post-P8 UI; the model-free half is usable now - docs/STUDIO_UI.md)
    studio_p = subparsers.add_parser(
        "studio", help="voice/performance front-end: API server + render costing")
    studio_sub = studio_p.add_subparsers(dest="command", required=True)

    st_serve = studio_sub.add_parser("serve", help="run the Studio API server")
    st_serve.add_argument("--data-root", default=None,
                          help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    st_serve.add_argument("--host", default="127.0.0.1",
                          help="bind address (0.0.0.0 to reach it from the laptop)")
    st_serve.add_argument("--port", type=int, default=8770)
    st_serve.add_argument("--profile", default=None,
                          help="audio profile (default: $SIGNALML_AUDIO_PROFILE or YAML)")
    st_serve.add_argument("--open", action="store_true", help="open a browser")
    st_serve.set_defaults(func=_cmd_studio_serve)

    st_plan = studio_sub.add_parser(
        "plan", help="price a render before committing to it (the Studio's cost bar)")
    st_plan.add_argument("score", help="score.json to render")
    st_plan.add_argument("--compare", default=None,
                         help="edited score.json: also report which phrases survive")
    st_plan.add_argument("--voice", default=None,
                         help="voice name; without it, cache state is unknown")
    st_plan.add_argument("--seed", type=int, default=0)
    st_plan.add_argument("--profile", default=None, help="audio profile")
    st_plan.add_argument("--min-rest", type=float, default=DEFAULT_MIN_REST_SEC,
                         help="phrase-split rest threshold in seconds")
    st_plan.add_argument("--data-root", default=None)
    st_plan.add_argument("--json", action="store_true", help="emit the plan as JSON")
    st_plan.set_defaults(func=_cmd_studio_plan)

    st_var = studio_sub.add_parser(
        "variance", help="show or replace a cached render's F0/duration track")
    st_var.add_argument("key", help="render cache key")
    st_var.add_argument("--apply", default=None,
                        help="edited variance JSON to persist as a NEW render")
    st_var.add_argument("--note", default="", help="why it was edited")
    st_var.add_argument("--data-root", default=None)
    st_var.set_defaults(func=_cmd_studio_variance)

    ship_p = subparsers.add_parser(
        "ship", help="transfer a corpus selection + this repo to the training rig")
    ship_sub = ship_p.add_subparsers(dest="command", required=True)

    plan_p = ship_sub.add_parser(
        "plan", help="resolve a selection into SHIP.json (paths + sizes + sha256)")
    plan_p.add_argument("--data-root", default=None,
                        help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    plan_p.add_argument("--what", default="rebuildable",
                        choices=["dataset", "rebuildable", "full", "unprocessed"],
                        help="dataset = trainer input only; rebuildable = clean/ + "
                             "align/ so the rig can rebuild recipes; full = + stems; "
                             "unprocessed = raw audio + sidecars of songs not aligned "
                             "yet, for the rig to separate/lyric/align")
    plan_p.add_argument("--prefix", default=None,
                        help="--what unprocessed: only files under this DATA_ROOT-"
                             "relative path, e.g. RAW/harvest")
    plan_p.add_argument("--name", default=None,
                        help="shipment name (default: the dataset/recipe name)")
    plan_p.add_argument("--dataset-name", default=None,
                        help="datasets/<name>/ to ship (--what dataset)")
    plan_p.add_argument("--recipe", default=None,
                        help="recipe yaml selecting the songs (default: configs/dataset.yaml)")
    plan_p.add_argument("--with-features", action="store_true",
                        help="include features/vocals.npz (recomputable on the rig)")
    plan_p.add_argument("--with-raw", action="store_true",
                        help="include the as-provided source audio for each song")
    plan_p.add_argument("--no-code", action="store_true",
                        help="skip the git bundle (data only)")
    plan_p.add_argument("--allow-dirty", action="store_true",
                        help="allow shipping from a dirty worktree (captures a patch)")
    plan_p.set_defaults(func=_cmd_ship_plan)

    serve_p = ship_sub.add_parser("serve", help="serve a plan over the LAN (sender)")
    serve_p.add_argument("--data-root", default=None,
                         help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    serve_p.add_argument("--name", default=None, help="shipment name to serve")
    serve_p.add_argument("--plan", default=None, help="explicit SHIP.json path")
    serve_p.add_argument("--host", default="0.0.0.0",
                         help="bind address; set the LAN IP explicitly if VPN or WSL "
                              "adapters confuse the default route")
    serve_p.add_argument("--port", type=int, default=8770)
    serve_p.add_argument("--token", default=None,
                         help="reuse a token (default: fresh random per run)")
    serve_p.set_defaults(func=_cmd_ship_serve)

    pull_p = ship_sub.add_parser("pull", help="fetch a served plan (receiver/rig)")
    pull_p.add_argument("url", help="http://<sender>:<port>/<token> as printed by serve")
    pull_p.add_argument("--data-root", default=None,
                        help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    pull_p.add_argument("--repo-dir", default=None,
                        help="where to clone/update the repo from the shipped bundle")
    pull_p.add_argument("--no-code", action="store_true",
                        help="data only; leave the repo alone")
    pull_p.set_defaults(func=_cmd_ship_pull)

    ver_p = ship_sub.add_parser(
        "verify", help="re-hash a landed shipment (run before a training run)")
    ver_p.add_argument("--data-root", default=None,
                       help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    ver_p.add_argument("--name", default=None, help="shipment name to verify")
    ver_p.add_argument("--plan", default=None, help="explicit SHIP.json path")
    ver_p.add_argument("--repo-dir", default=None, help="repo root, to check code items")
    ver_p.set_defaults(func=_cmd_ship_verify)

    # doctor — preflight this machine
    doctor_p = subparsers.add_parser(
        "doctor", help="preflight: python/uv/torch-CUDA/submodule/DATA_ROOT/disk")
    doctor_p.add_argument("--data-root", default=None,
                          help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    doctor_p.add_argument("--plan", default=None,
                          help="SHIP.json to size the free-space check against")
    doctor_p.add_argument("--check-mfa", action="store_true",
                          help="also probe the conda 'aligner' env (slow; alignment only)")
    doctor_p.set_defaults(func=_cmd_doctor)

    # sing — S8 (P8 plumbing; the model call sits behind --backend)
    sing_p = subparsers.add_parser(
        "sing",
        help="[P8] score.json + voice (+ backing WAV) -> mixed mono WAV",
        description="Render a score with a voice and write one mono WAV at the active audio "
                    "profile's sample rate. Phrases are rendered one by one and cached, so a "
                    "re-run (or an edited score) only re-renders what changed. With --backing "
                    "the vocal is mixed over that track; without it the output is the "
                    "loudness-normalised vocal alone. Only the 'stub' backend exists until "
                    "the first checkpoint is trained: it renders deterministic placeholder "
                    "tones, not singing.",
    )
    sing_p.add_argument("score", help="score.json to render (signalml-score/0.2)")
    sing_p.add_argument("--voice", required=True,
                        help="voice name in DATA_ROOT/voices, or a path to a voice directory")
    sing_p.add_argument("--backing", default=None,
                        help="backing-track WAV to mix under the vocal (any rate/channels: "
                             "resampled to the profile and folded to mono)")
    sing_p.add_argument("--out", default=None,
                        help="output WAV (default: DATA_ROOT/out/<song>_<voice>.wav)")
    sing_p.add_argument("--backend", default="stub", choices=sorted(BACKENDS),
                        help="synthesis backend (default: stub)")
    sing_p.add_argument("--seed", type=int, default=0,
                        help="render seed; part of the cache key (default 0)")
    sing_p.add_argument("--profile", default=None,
                        help="audio profile (default: $SIGNALML_AUDIO_PROFILE or YAML)")
    sing_p.add_argument("--min-rest", type=float, default=DEFAULT_MIN_REST_SEC,
                        help="phrase-split rest threshold in seconds (default "
                             f"{DEFAULT_MIN_REST_SEC})")
    sing_p.add_argument("--vocal-lufs", type=float, default=DEFAULT_VOCAL_LUFS,
                        help=f"integrated loudness of the vocal in the mix (default "
                             f"{DEFAULT_VOCAL_LUFS} LUFS)")
    sing_p.add_argument("--backing-offset-db", type=float, default=DEFAULT_BACKING_OFFSET_DB,
                        help="how far below the vocal the backing sits (default "
                             f"{DEFAULT_BACKING_OFFSET_DB} dB)")
    sing_p.add_argument("--length", choices=["longest", "vocal", "backing"], default="longest",
                        help="mix length when vocal and backing differ: keep the longest "
                             "(default), or fit to the vocal / the backing")
    sing_p.add_argument("--force", action="store_true",
                        help="re-render every phrase, ignoring the cache")
    sing_p.add_argument("--data-root", default=None,
                        help="data root (default: $SIGNALML_DATA_ROOT or ./data)")
    sing_p.set_defaults(func=_cmd_sing)

    for name in sorted(STAGES):
        if name not in _IMPLEMENTED:
            _add_stub(subparsers, name)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
