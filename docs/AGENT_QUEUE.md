# Agent Queue — what an unattended session works on

> **Purpose.** Logan's scarce resource is *his time*, not tokens. This file removes the
> "what should I point Claude at?" step, and — more importantly — stops unattended
> sessions from spending a week's tokens on work that isn't on the critical path.
>
> **Read this file first in any unattended session** (scheduled Friday run, or `/nextup`).
> It is the single source of truth for priority. `MIGRATION_PLAN.md` says what the phases
> are; this file says what to *do next given what's blocked*.

---

## The one rule that matters

**The project is a singing-voice AI and music studio.** Everything else — emotional
speech (D10), wave-3 talk/act/sing, instrumental generation (P9) — is downstream of that
and has *no consequence* until the singing MVP exists.

A session that burns its budget on Tier C while Tier A items are unblocked has failed,
even if the code is good. When in doubt, pick the lower-numbered tier.

### Why this file exists

2026-09-18: a session with spare tokens and no direction built out the emotion corpora
(D10) — 4,847 lines, correct work, wrong priority. Worse, it branched from
`aligner-eval-harness` (unreviewed P5.4 work on the critical path) instead of from `main`,
stacking off-path code on top of work Logan still needed to review. Both failures are
addressed by the protocol below.

---

## Session protocol

1. **Branch from `dev`.** `dev` is the integration trunk — finished work merges back into it, so the next session starts from everything done so far. `main` is the public release line and moves only by a deliberate release. Never branch from another unreviewed branch. Name it for the queue id:
   `a2-mel-contract`, not `misc-fixes`.
   **If `dev` is not on the remote** (a cloud session sees only `origin`, and `dev` has
   not been pushed there), branch from `origin/main` and say so in your Review-queue
   line, so Logan knows to rebase it onto `dev`. A cloud session that is assigned a
   branch name uses that name.
2. **One queue item per session.** Finish it or leave it clearly half-done with a note —
   do not start a second item to fill leftover budget. Spare budget goes to depth on the
   same item (tests, edge cases, docs), not breadth.
3. **Never merge. Never touch `main` or `dev`.** Commit on the branch and stop. A local
   session never pushes. A cloud session runs in a container that is thrown away
   afterwards, so it pushes its own branch, and only that branch, or the work is lost.
4. **The dev loop gates the commit:** `python -m uv sync`, `python -m uv run pytest`,
   `python -m uv run ruff check .` — all green, or the commit message says plainly what
   is failing and why.
5. **Update this file in the same commit:** move the item's status, and add a line to
   *Review queue* below. That is how the next session knows what happened, and how Logan
   reviews cheaply.
6. **If every Tier A and B item is blocked**, say so in the Review queue and stop. Do not
   fall through to Tier C to look busy — an honest "nothing unblocked this week" is worth
   more than off-path code.

### What unattended sessions may NOT do

- Download corpora, run GPU work, or anything needing the rig (the borrowed RTX 4090) or
  `DATA_ROOT` audio.
- Resolve a 🔴 decision point in `DECISION_POINTS.md`. Sessions may *prepare* a decision
  (lay out options, verify maintenance state of a dependency, write the memo) — Logan makes
  the call.
- Change a stage contract, schema version, or `configs/audio.yaml` without flagging it at
  the top of the Review queue entry in capitals.

---

## Review queue — branches waiting on Logan

Newest last. One line each: what it is, whether it's critical path, and the verdict needed.

| Branch | Tier | What | Needs |
|---|---|---|---|
| `emotion-corpora-survey` | C (D10) | EARS + CREMA-D adapters, emotion contract, labeller calibration, 4,847 lines | Low urgency, and deliberately **left out of `main`** on rig day 2026-09-20. Rebase onto `main` when it is wanted |
| `claude/peaceful-archimedes-t3t1yo` (from `origin/main`: `dev` is not on the remote) | review + workflow (asked for in an interactive session, 2026-12-12) | **NEW `analysis.json` FIELDS `align.<variant>.stale` AND `dereverb.clean_fingerprint`; NEW `inputs` IN `lyrics/resolve.json`. ALIGN NOW FAILS A SONG WHOSE RESOLVED LYRICS ARE STALE (re-run `lyrics --resolve`). MASKING HELPERS REQUIRE `rng`; `mels_from_chunks` REQUIRES `sr`. Manifest schema, `configs/audio.yaml` and the render key unchanged.** A code review of `signalml/`: 20 verified bugs fixed, each with a regression test that fails on the old code (artifacts outliving the audio or lyrics they were made from, dataset segmentation / corpus filter / speaker-folder collisions, ship path checks, `.ds` slurs, numerics); plus `.gitattributes` for `*.ps1`, CI (`.github/workflows/dev-loop.yml`), and this protocol's `dev`-vs-cloud gap | Review the two fix commits. Rebuilt datasets can differ for songs with a run of phones longer than `max_clip_sec` (segmentation fix). Six findings left for a verdict, and two checked non-bugs: `docs/notes/code_review_2026-12-12.md` |

**Already in `main`** (found by the 2026-12-12 review, which took their rows out of the
table above): `dereverb-preprocess` (70f256d), with the `phrase-quality-gate` branch it
was stacked on (ec37206), and `public-singing-datasets` (fd4ee45), all through the
`v5-rig` merge. Whether the verdicts their rows asked for were all given (dereverb before
the v5 build; the language call on the non-English sets; the gated sets) is not recorded
here.

**Merged 2026-11-20** (branch audit — the start of the `dev` trunk): `b4-contract-tests` (B4 contract/idempotency tests + two CLI crash fixes; of its open questions, `.gitattributes` for `*.ps1` is answered on `claude/peaceful-archimedes-t3t1yo`, and whether `--force` resets downstream `status.*` still stands), `a6-perf-timing` (A6 first slice), `manifest-keep-unknown`.

**Merged to `main` 2026-09-20** (rig day — Logan's call to land everything but the
emotion branch): `rig-prep` (P7.3 `signalml train` wrapper, preflight, run records,
`trainer_opts`, `overfit_v1` / `full_acoustic_v2` recipes, bootstrap-script fixes —
`scripts/bootstrap_rig.ps1` had never parsed under PowerShell 5.1), `aligner-eval-harness`
(P5.4 eval + drift, landed unreviewed), `agent-queue` (this file).

---

## Tier A — critical path, laptop-doable

The singing MVP and the studio around it. These need no GPU and no corpus.

### A1. Studio front-end (D11)

`docs/STUDIO_UI.md` is a ~355-line interaction design with **zero implementation**.
`signalml/studio/api.py` (619 lines) already exposes the model-free half.
Build the UI against that API with stubbed model responses: shell, left rail, transport,
queue widget, then Screen 1 (Voice Lab), Screen 2 (Performance), 2½ (targeted repair, D12),
Screen 3 (Bank manager).
**Split across sessions — one screen per session.** Biggest single chunk of unblocked
critical-path work in the repo.
**Done when:** each screen renders and drives the real API for every model-free verb.

### A2. D5 — lock the mel contract

🟠 *silent-failure zone.* Mel parameters that disagree between stages corrupt training with
no error. CLAUDE.md already names hardcoded 22050s as a known bug class.
**Do:** single source of truth in `configs/audio.yaml`, a validator that fails loudly on
mismatch, artifacts recording their profile, a test that catches a deliberately mismatched
profile.
**Done when:** a wrong-profile artifact cannot reach a dataset without an explicit error.

### A3. D3 — phone-set reconciliation (MFA IPA ↔ trainer dictionary)

🔴 decision, but the *mapping work* is delegable. DiffSinger's dictionary and `mfa_ipa/en_v1`
must agree, including slur/stress representation.
**Do:** build the mapping table in `signalml/score/phoneset.py`, enumerate the phones that
don't map cleanly, write the memo. **Logan decides the unmappable cases.**
**Done when:** every phone in the corpus maps or appears on a short exceptions list.

### A4. P8 plumbing — synth CLI + mixdown

Delegable per `DECISION_POINTS.md`, nominally "once P7 emits any checkpoint" — but the CLI,
the mixdown path and the golden-path test can be built against a **stub checkpoint** now,
so that P7's first real checkpoint meets finished plumbing.
**Done when:** one command turns (score.json, voice, backing track) into a mixed WAV, with
the model call behind an injectable backend.

### A5. S5b "transcribe" stage skeleton (D1) ✅ DONE 2026-09-22

Built, plus more than the item asked for: `signalml transcribe` (manifest-driven,
injectable backend, 15 offline tests), `ph_num` in S6b, `signalml dataset
variance-config`, and the first bake-off — SOME over five real songs on CPU, mean note
coverage 0.950. Maintenance state checked as asked, and it had moved: SOME is superseded
by **GAME**, and SOME's *weights* are CC BY-NC-SA 4.0 while its code is MIT. Logan's call
recorded. Full write-up: `docs/notes/note_transcription.md`. D1 is now 🟡, and Logan's own
note transcriber is an endorsed direction in OPEN_QUESTIONS.

**What is left for variance training:** notes over a whole dataset (SOME's `batch_infer.py`,
~2 clips/s on CPU) then `signalml train variance`.

### A6. Pipeline performance instrumentation ✅ DONE (first slice) — branch `a6-perf-timing`

`docs/notes/perf_instrumentation.md` has the design. Built: `signalml/perf.py` (`Timer`,
`SIGNALML_PERF=0` off switch, never raises), per-song `timing` in the `clean` and
`features` sections of `analysis.json`, and `manifest report --timing`.
**Not built (still in the design doc):** the per-run `DATA_ROOT/runs/*.json` record with
incremental writes, `signalml perf report`, and timing for separate / align / dataset /
acquire. Align is the high-value one and needs the incremental-write path first.

---

## Tier B — makes rig time and review time cheaper

Do these when Tier A is blocked, or when a session has budget left over and A-depth is done.

- **B1. Rig runbooks.** Exact command sequences for corpus onboarding, MFA install, P2–P5
  batch runs. Rig time should be spent *running*, not deciding. Draft from README + plan.
- **B2. D6 — vocoder training recipe.** We decided *that* we train our own, not *how*. Write
  the recipe: data requirements, schedule, eval gates, the NC-weights firewall.
- **B3. D9 — dataset curation & QC policy** plus the sampling scripts to enforce it.
- **B4. Test and fixture coverage gaps.** 59 modules, 25 test files. Find contract tests that
  don't exist yet; CLAUDE.md requires one per stage.
  ✅ DONE 2026-11-03 on `b4-contract-tests` (awaiting review) — see
  `docs/notes/test_coverage_audit.md` for the per-stage table and what is still uncovered.

---

## Tier C — wave-3 and beyond (only when A and B are exhausted)

Not "someday never" — genuinely endorsed direction, just *after* the singing MVP. Emotional
speech (D10) is the eventual payoff of the singing work: "emotional music notes" controlling
tone and delivery in TTS. It cannot be evaluated until the singing model exists.

- Continue D10 emotion corpora (branch from `dev`).
- P9 symbolic-first instrumental generation.
- Universal-phoneme-set cross-lingual work (Gaelic wave-2).

---

## Blocked — do not attempt unattended

| Item | Blocked on |
|---|---|
| P7 training (acoustic / variance / vocoder) | the rig (RTX 4090) |
| P5 corpus runs, MFA install, SOFA eval | rig + dataset |
| D1 note-transcription bake-off | 5–10 real separated vocals on the rig |
| Corpus onboarding (`manifest scan` over real folders) | dataset on the rig |
