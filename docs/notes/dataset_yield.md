# Where the singing goes: `signalml dataset yield` (2026-12-05)

**Why it exists:** new batches (data_13 and the ones around it) seemed to bring much
less training audio than their length suggests. The dataset card counts only what
comes out: hours kept, gated phrases, and the number (not the length) of dropped clips.
Most of the loss happens where the card can't see it. This report runs `dataset
build`'s own selection and segmentation (`_select`, `cut_song`), writes nothing, and
puts every voiced 10 ms of every song into exactly one bucket.

```
signalml dataset yield --recipe configs/dataset.full_v5.yaml --group "*13*"
signalml dataset yield --recipe configs/dataset.full_v5.yaml --by singer --csv yield.csv
```

"Voiced" means the S4 silence map (`clean.stems.vocals.silence`), the same quantity
`align_score` divides by. A song that was never cleaned counts its file duration instead.

| bucket | what took it | where to look |
|---|---|---|
| `kept` | inside a training clip | |
| `skipped: …` | the whole song: a recipe filter, or a missing stage output (no `utterances*.json`, no current `quality*.json`, wrong profile, no singer) | usually operational: run the missing stage |
| `outside phrases: edges` | before the first or after the last planned utterance: an intro or outro beyond the lyrics, a held last note more than 1 s past Whisper's last word | `align_chunks.EDGE_MARGIN_SEC` |
| `outside phrases: gaps` | between utterances: singing the text does not cover (ad-libs, **repeats the pasted lyrics abbreviate**), or a gap of 4 s or more | `heard words not in text`, `repeat markers` columns |
| `gated: <reason>` | the phrase gate: `low_hnr`, `floor_frac`, `floor_run`, `long_phone`, `unsure_lyrics` | `median_hnr_db`, `longest_utterance_sec` |
| `clip: spn` | a whole clip (up to 15 s) dropped for one unknown-word phone | `g2p_model` in the align config |
| `clip: too short` | a fragment under `min_clip_sec`, often stranded next to a gated phrase | |
| `aligned as silence` | inside the aligned stretch, but MFA put no phone there (a phone gap of `split_gap_sec` or more) | |

## Suspects to check first on data_13

These are code paths that can remove a lot of audio. Which one actually does is a
question for the report on the rig: none of them has been measured on data_13 yet.

1. **Lyrics that abbreviate repeats.** `import-batch` and `lyrics --resolve` drop
   `[Chorus]` placeholders and `(x2)` / `Repeat chorus` lines, and add no words in
   their place (on purpose: re-inserting repeats hurt clean lyrics, see
   `chunked_alignment.md`). The phrase planner then leaves every repeated chorus out of
   all utterances. On a pop structure that can be half the singing. Signs: a large
   `outside phrases: gaps` / `edges` share, a high `heard words not in text` count,
   and `repeat markers` > 0. Fix in the source lyrics: write the repeats out.
2. **A song with no clean dips becomes one long utterance.** The planner cuts only at
   dips of at least 12 dB lasting at least 0.10 s (`MIN_REST_SEC`, added 2026-10-08).
   Reverberant or legato singing may have none, and then a large part of the song is
   one MFA utterance, the failure mode phrase alignment exists to avoid. If it
   collapses, a single `floor_run` / `long_phone` decision gates all of it. Signs:
   few utterances, `longest_utterance_sec` far above the ~25 s p95, most of the
   song under `gated: floor_*`.
3. **The HNR gate (13 dB, separated audio only) penalises vibrato, not just damage.**
   A synthetic probe through `phrase_quality.measure_phrases`, perfectly clean apart
   from mild breath noise at -20 dB: about 19 dB at a ±50 cent vibrato, 17 dB at
   ±100, 15 dB at ±150, 13.5 dB at ±200, and under 13 dB at ±150 with breath at -15 dB.
   Pitch and sample rate barely move it. A singer with wide vibrato or a breathy
   style can therefore lose clean phrases. The 13 dB cutoff was calibrated on pop covers.
   Signs: `gated: low_hnr` concentrated on one singer (`--by singer`), and that
   singer's `median_hnr_db` sitting in the 11–15 dB range.
4. **Out-of-dictionary words.** Without `g2p_model` in the align config, each OOV word
   is an `spn` phone, and every clip holding one is dropped whole. Sign: the
   `clip: spn` bucket.
