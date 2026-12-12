# Code review, 2026-12-12

Asked for in an interactive session: review the code, fix what is wrong, improve the
workflow. Branch `claude/peaceful-archimedes-t3t1yo`, from `origin/main` at `c8c13df`
(`dev` is not on the remote). Dev loop before: 693 passed, 1 skipped, 3 failed (the CRLF
tests below). After: everything passes, on Python 3.11 and 3.13.

## Fixed

Two commits, `80e9375` (stages) and `b9d171a` (everything else). Each fix has a
regression test that fails on the old code.

**Artifacts that outlived their inputs** (each was read as current):

1. `align --variant` outputs never touch the manifest, so after `lyrics --scrub` or a
   re-trimmed import, `phones.<variant>.json` kept feeding datasets. Both now flag every
   `align.<variant>` section `stale`; `align` redoes a stale variant and `dataset build`
   skips one until it has.
2. `dataset build` used a main phrase-mode alignment whose `aligned` flag had been reset.
3. A whole-song re-align left the previous phrase run's `utterances.json` for the phrase
   gate and the de-reverb verdicts. It is now removed.
4. `lyrics --resolve` never redid a song, so fixed lyrics (or a re-run `lyrics --check`)
   were aligned as the old `resolved.txt`, even with `align --force`. `resolve.json` now
   records its inputs' hashes: changed songs are resolved again, and `align` fails a
   song whose resolution is stale instead of aligning it.
5. De-reverbed audio made from an earlier clean (another profile or gain) was spliced in
   sample for sample. The stage records a fingerprint of the clean stage's record and
   remakes the audio when it changes; older outputs are held to same rate and length.
   `dataset build` counts stale audio as missing and uses the original.
6. `Manifest.next_id` could reuse an id whose `songs/<id>/` folder was still on disk (a
   record removed by hand), and the new song inherited the old one's files.
7. The transcriber's work dir kept the last run's note file, which passed for this run's
   output when the tool exited 0 without writing one.

**Dataset build:**

8. `segment_phones` forgot the remainder's gaps after a split and forced the next split
   mid-phrase, where the clip padding labels sung audio `SP`.
9. `"(untagged)"` now works in `exclude_corpora` as well as `corpora`, and recipe corpus
   names are normalised the way the manifest's tags are.
10. Distinct singers whose names sanitize alike ("anna b", "anna-b") shared one folder and
    one `spk_id`. Colliding names now get a short hash; other names are unchanged.
11. `write_variance_config` copied four of the seven audio keys, and `signalml train`
    checks the profile only when all seven are present, so variance runs skipped it.

**Transfer, servers, export:**

12. `ship pull` wrote wherever the served plan said. A plan name or item path that is
    absolute, has a drive or `..`, or uses backslashes is now refused before anything is
    written (`Path(root) / "C:/x"` replaces the root rather than joining it).
13. The ship server answered a suffix range (`bytes=-N`) with the first N+1 bytes.
14. The studio server read a negative `Content-Length` as `rfile.read(-1)`: an unbounded
    read past the body cap that blocks on a kept-alive socket. The review server now
    answers a non-numeric one with a 400 instead of dropping the connection.
15. `score to-ds` turned a gap before a slur into a rest note, which handed the slurred
    note to `SP` (sung as silence). The note now holds through the gap.
16. `words_in_text` (g2p) split "don’t" in two: its apostrophe class was three ASCII
    quotes.

**Numerics and conventions:**

17. `chunked_apply` with `num_overlap: 1` zeroed two samples at every chunk seam.
18. torchcrepe F0 (hop 186 at 16 kHz against the profile's 185.76) drifted ~0.3 s behind
    the mel over a four-minute song. Each profile frame now takes the F0 nearest in time.
19. `mels_from_chunks` built its filterbank for librosa's default 22.05 kHz and ignored
    `fmax`. It now requires `sr`.
20. Every masking-track helper fell back to an unseeded `random.Random()`. `rng` is now
    required wherever randomness is always used, and pitch augmentation raises without it.

## What changes for you

- **Rebuilt datasets can differ** for songs with a run of phones longer than
  `max_clip_sec` (fix 8), and for singers whose names collide (fix 10).
- **`align` can now fail a song** with "lyrics or lyrics/asr.json changed since
  `signalml lyrics --resolve`". Run `lyrics --resolve` again; it redoes only those songs.
- New fields: `analysis.json` `align.<variant>.stale` and `dereverb.clean_fingerprint`;
  `lyrics/resolve.json` `inputs`. Files written before them count as current (de-reverb
  audio: same rate and length). The manifest schema, `configs/audio.yaml` and the render
  key are unchanged.
- `mels_from_chunks` needs `sr=`, and the masking helpers need `rng=`.
  `scripts/build_dataset_example.py` is updated; nothing else called them.

## Not fixed: needs your verdict

1. **Score note ids (D12).** `Score.ensure_ids` mints above the highest id present, so
   the id of a deleted *last* note is handed out again, although its docstring says
   otherwise. A saved reference to that id then points at the new note, with no error.
   Fixing it needs a high-water mark stored in `score.json`, which is a schema change.
2. **Render cache.** `studio.write_variance` saves a `RenderRecord` with no audio, and
   `find_cached` treats any record as a hit, so the studio plan counts an
   edited-variance render as already rendered. Nothing renders yet; P8's cache hit
   should require the audio artifact.
3. **Manifest writes.** `Manifest.save()` writes its whole in-memory snapshot without the
   lock. An import (`manifest scan`, `import-batch`, the dataset importers) running while
   a stage commits can drop that stage's commits, and a commit can drop the import's new
   records. Possible fixes: a locked re-read-and-merge in `save()`, or a check before
   `os.replace`. The lock is not reentrant (`lyrics.scrub` calls `save()` while holding
   it), so `save()` cannot simply take it.
4. **Frame drift, dev profile only.** `align_chunks` and `phrase_quality` frame at
   `int(sr * 0.01)` samples (220 at 22.05 kHz) but time frame *i* as `i * 0.01` s: 0.23%
   drift, about 0.5 s by the end of a four-minute song. At 44.1 kHz the hop is exactly
   441, so prod is unaffected.
5. **`Manifest.commit` keeps an old `align_score`** when a re-align computes none
   (quality fields prefer non-None), so a stale score can pass `min_align_score`.
6. **Still open from B4:** `--force` on an upstream stage does not reset downstream
   `status.*` flags.

When P8 renders from `.ds` files, the score-to-`.ds` conversion belongs in the render
key: fix 15 changes its output for scores with a gap before a slur.

## Checked: not bugs

- Studio checkpoint precedence: the pointer file beats `SIGNALML_CHECKPOINT`, and the code
  and `test_checkpoint_pointer_beats_env` agree. The docstring's reason ("a per-run
  override should beat a machine default") reads the other way if the env var is the
  per-run override, so it could use a clearer sentence.
- The studio plan prefers a voice's pinned checkpoint over the active one. That is right:
  a voice is not portable across checkpoints without `voice reproject`.

## Workflow

- `.gitattributes`: `*.ps1 text eol=crlf`, the one line the B4 audit proposed. The blobs
  stay LF; every checkout is now CRLF, so `test_powershell_scripts_use_crlf` passes on
  Linux (it failed in every cloud session) and the scripts work from any clone.
- CI: `.github/workflows/dev-loop.yml` runs sync (`--locked`), pytest and ruff on Ubuntu
  (Python 3.11, the floor, and 3.13) and on Windows (3.13), and parses every
  `scripts/*.ps1` with Windows PowerShell 5.1. **It has not run yet:** GitHub refused
  the first run's jobs before they started ("your account is locked due to a billing
  issue"), so every push shows a failed check until the account's billing is sorted.
  Locally the suite passes on 3.11 and 3.13, and actionlint finds nothing; the Windows
  jobs are untested.
- `docs/AGENT_QUEUE.md`: the session protocol says what to do when `dev` is not on the
  remote, and that a cloud session must push its own branch (its container is thrown
  away). Two Review-queue rows whose branches are already in `main` are moved out, and
  the operational "5090" references now say the rig's 4090. `/nextup` defers to the
  protocol instead of restating it: its copy said `main`.
- README: current status, the rig recipes are sized for the 4090, CI. The `pyproject.toml`
  comment no longer shows the `--upgrade` command the README warns does nothing.
