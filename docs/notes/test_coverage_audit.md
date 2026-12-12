# Test coverage audit — contract + idempotency (queue item B4)

Audited 2026-11-03 against `main` @ `0163307`. Scope is CLAUDE.md's rule: *every stage is
idempotent and has a contract test against `tests/fixtures/` (CPU-only, offline)*.
Everything here runs offline with injected backends; no model is downloaded.

Baseline before this work: **635 passed, 1 skipped, 3 failed** (the 3 failures are
pre-existing, see "Not fixed" below). After: **680 passed, 1 skipped, same 3 failed**;
`ruff check .` clean.

## Result per stage

"Contract" = a test pins the stage's I/O and `status.*` update. "Idem." = a test shows a
second run is a no-op. "CLI" = `signalml <cmd>` is driven through `cli.main` (argument
names, exit code, summary line). "Handoff" = the stage is run on the *real* output of the
previous stage rather than on a hand-built fixture.

| Stage / area | Contract | Idem. | CLI | Handoff | After (new file) |
|---|---|---|---|---|---|
| manifest scan / report | yes | yes | yes | n/a | — |
| manifest `set-corpus`, `retag` | yes (API) | yes (API) | **no** | n/a | CLI + byte-identical rerun (`test_cli_contracts`) |
| acquire (S1) | yes | yes | partial (no-URL only) | n/a | — |
| separate (S3) | yes | yes | idle only | n/a (first stage) | chain (`test_stage_contracts`) |
| clean (S4) | yes | yes | idle only | **no** | chain; failed-song isolation + retry |
| features (S6) | yes | yes | **no** | **no** | chain; CLI run / rerun / `--force` / `--limit` / failure exit code |
| align (S5) | yes | yes | idle only | **no** | chain (align score derived from clean's silence map); MFA-misses-one-song retry |
| lyrics / `--check` / `--resolve` / `--scrub` | yes | yes | **no** | n/a | idle-path CLI for all four modes |
| quality, dereverb | yes | yes | **no** | n/a | idle-path CLI (no model built when idle) |
| transcribe (S5b) | yes | yes | **no** | **no** | chain (coverage derived from align's `phones.json`); CLI failure exit code, flag stays unset |
| dataset build (S6b) | yes | yes at API, **no at CLI** | **no** | **no** | chain; byte-identical `--force` rebuild; CLI rebuild contract (**bug fixed**) |
| dataset `variance-config` | yes | yes | **no** | n/a | CLI error path |
| train wrapper (plan/preflight/run record) | yes | yes | yes | n/a | — |
| train `status` | yes (injected runner) | n/a | **no** | n/a | CLI with missing trainer venv (**bug fixed**) |
| score (`from-midi`, `upgrade`, `validate`, `to-ds`) | yes | **no** | yes | n/a | determinism, `upgrade` no-op keeps note ids, `validate` read-only |
| score `from_musicxml` | **no** | n/a | n/a | n/a | pinned as a declared stub (`NotImplementedError`, names P6.4) |
| synth render cache key | yes, hand-kept field list | n/a | n/a | n/a | iterates `RenderInputs.model_fields`, so a future field that misses the key fails |
| stub stages `voice`, `sing`, `render` | `sing` only | n/a | `sing` only | n/a | all three exit 2 and say "not implemented" |
| cross-stage chain | **none** | **none** | — | — | separate → clean → features → align → transcribe → dataset, full second pass is byte-identical and builds no backend |

New files (existing tests untouched): `tests/test_stage_contracts.py` (8),
`tests/test_cli_contracts.py` (20), `tests/test_score_synth_contracts.py` (17).

## Real bugs the new tests exposed (fixed, minimal)

1. **`signalml dataset build` crashed with a traceback when the dataset already existed.**
   `build()` correctly refuses to clobber (`FileExistsError`), but `_cmd_dataset_build`
   did not catch it, so the second run of an "idempotent" command printed a stack trace.
   Now: message on stderr (it already says "rebuild with --force"), exit 1, dataset
   directory untouched. Test: `TestDatasetCli::test_build_and_rebuild_contract`.
2. **`signalml train status` crashed with `FileNotFoundError` when the trainer venv does
   not exist** (any machine that is not the rig — e.g. the laptop, or this container).
   The probe only handled a non-zero return code, not a failure to launch. Now it returns
   the same `{"error": ...}` the rest of the status code already handles, pointing at
   `scripts/bootstrap_rig.ps1`; the CLI exits 1. Test:
   `TestTrainStatusCli::test_missing_trainer_venv_is_a_clean_error_not_a_traceback`.

Each fix is a few lines in `signalml/cli.py` / `signalml/train/status.py`.

## Not fixed — recorded for Logan

* **3 pre-existing failures in `tests/test_scripts.py::test_powershell_scripts_use_crlf`**
  (`bootstrap_rig.ps1`, `fetch_dev_vocoder.ps1`, `onboard_full.ps1`). The blobs in git are
  LF; the test expects CRLF, which holds on Windows only through `core.autocrlf`. On any
  Linux checkout (including cloud sessions) it fails. There is no `.gitattributes`. A
  one-line `.gitattributes` (`*.ps1 text eol=crlf`) would make the repo itself carry the
  guarantee; left alone because it changes line endings across files.
  **Fixed 2026-12-12** on `claude/peaceful-archimedes-t3t1yo` with exactly that line: the
  blobs stay LF and only the three `.ps1` checkouts change (`code_review_2026-12-12.md`).
* **Forcing an upstream stage does not reset downstream flags.** `clean --force` (and
  `separate --force`) rewrite audio but leave `featurized` / `aligned` / `transcribed`
  true, so the artifacts downstream of the rewritten audio are stale and nothing reruns
  them. Read from the code, not exercised by a test; `lyrics --scrub` shows the project
  already resets `aligned` by hand where it mattered. Needs a decision (cascade the reset,
  or warn) before it is tested.
* The forced-rerun chain test only pins that `--force` on `clean`/`features` is
  deterministic and preserves other stages' `analysis.json` sections. It does not assert
  anything about the stale-downstream behaviour above.

## Still uncovered (honest list)

* CLI wrappers with no CLI-level test: `manifest import-*` (batch, stems, medleydb,
  gtsinger, csd, ravdess/vocadito/m4singer, nus48e, multitrack, vocalset), `harvest
  plan|inbox|fetch`, `studio serve|plan|variance`, `review serve|singers|apply`, `dash`,
  `ship pull`. Their library functions have tests; only the argparse glue does not.
* Real backends (Demucs/RoFormer build, MFA subprocess, Whisper, SOME/GAME, torchcrepe,
  RMVPE) are, by design, not run offline; only their injection seams are tested. The
  rig is the only place those are exercised.
* `align` CLI beyond the idle path: the CLI cannot inject the MFA runner, so a CLI
  end-to-end needs a seam (or a fake `mfa` executable on PATH) first.
