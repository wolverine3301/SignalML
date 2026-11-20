"""Score / synth / CLI-stub contracts (B4) - offline, CPU-only.

* Every ``RenderInputs`` field must reach the cache key. The per-field test in
  test_targeted_edit.py is a hand-kept list; this one iterates ``model_fields`` so a
  field added later without joining the key (CLAUDE.md: the one *silent* failure mode of
  the render cache) fails here instead of serving stale audio.
* ``score`` commands are idempotent: the same input twice gives the same bytes, and
  ``upgrade`` of an already-current score changes nothing (note ids are never renumbered).
* Unimplemented stages fail loudly, with their migration phase, rather than succeeding.
"""

from __future__ import annotations

import json

import mido
import pytest

from signalml.cli import STAGES, main
from signalml.score import load_score
from signalml.score.from_musicxml import score_from_musicxml
from signalml.synth.render import RenderInputs


def _inputs(**kw) -> RenderInputs:
    base = dict(segment_hash="a" * 64, voice="aurora", embedding_sha256="b" * 64,
                checkpoint_sha256="c" * 64, audio_profile="prod", seed=7,
                config_sha256="d" * 64)
    base.update(kw)
    return RenderInputs(**base)


@pytest.mark.parametrize("name", list(RenderInputs.model_fields))
def test_every_render_input_field_reaches_the_cache_key(name):
    base = _inputs()
    current = getattr(base, name)
    changed = (current + 1 if isinstance(current, int)
               else "x" * 64 if current is None else current + "-changed")
    assert _inputs(**{name: changed}).cache_key() != base.cache_key(), (
        f"RenderInputs.{name} does not change cache_key() - a stale-audio bug. Add it "
        f"to the key and bump RENDER_KEY_VERSION.")


def _midi(path):
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    for note in (67, 69):
        track.append(mido.Message("note_on", note=note, velocity=90, time=0))
        track.append(mido.Message("note_off", note=note, velocity=90, time=480))
    mid.save(str(path))
    return path


@pytest.fixture()
def score_inputs(tmp_path):
    lex = tmp_path / "lex.json"
    lex.write_text(json.dumps({"shine": [{"phones": ["ʃ", "aj", "n"], "stress": 1}],
                    "star": [{"phones": ["s", "t", "ɑː", "ɹ"], "stress": 1}]}),
                   encoding="utf-8")
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_text("shine star", encoding="utf-8")
    return _midi(tmp_path / "v.mid"), lyrics, lex


class TestScoreCommands:
    def _from_midi(self, tmp_path, score_inputs, out):
        midi, lyrics, lex = score_inputs
        return main(["score", "from-midi", str(midi), "--lyrics", str(lyrics),
                     "--lexicon", str(lex), "--g2p", "none", "--out", str(out)])

    def test_from_midi_is_deterministic(self, tmp_path, score_inputs):
        a, b = tmp_path / "a.json", tmp_path / "b.json"
        assert self._from_midi(tmp_path, score_inputs, a) == 0
        assert self._from_midi(tmp_path, score_inputs, b) == 0
        assert a.read_bytes() == b.read_bytes()

    def test_from_midi_needs_a_pronunciation_source(self, tmp_path, score_inputs, capsys):
        midi, lyrics, _ = score_inputs
        rc = main(["score", "from-midi", str(midi), "--lyrics", str(lyrics),
                   "--g2p", "none", "--out", str(tmp_path / "o.json")])
        assert rc == 1 and "--lexicon" in capsys.readouterr().err
        assert not (tmp_path / "o.json").exists()

    def test_upgrade_of_a_current_score_is_a_noop_and_keeps_ids(self, tmp_path, score_inputs):
        path = tmp_path / "s.json"
        assert self._from_midi(tmp_path, score_inputs, path) == 0
        ids = [n.id for n in load_score(path).notes]
        before = path.read_bytes()
        assert main(["score", "upgrade", str(path)]) == 0
        assert main(["score", "upgrade", str(path)]) == 0
        assert path.read_bytes() == before
        assert [n.id for n in load_score(path).notes] == ids

    def test_validate_never_modifies_the_file(self, tmp_path, score_inputs):
        path = tmp_path / "s.json"
        assert self._from_midi(tmp_path, score_inputs, path) == 0
        before = path.read_bytes()
        assert main(["score", "validate", str(path)]) == 0
        assert path.read_bytes() == before

    def test_to_ds_is_deterministic(self, tmp_path, score_inputs):
        path = tmp_path / "s.json"
        assert self._from_midi(tmp_path, score_inputs, path) == 0
        assert main(["score", "to-ds", str(path)]) == 0
        first = (tmp_path / "s.ds").read_bytes()
        assert main(["score", "to-ds", str(path)]) == 0
        assert (tmp_path / "s.ds").read_bytes() == first


class TestUnimplementedStages:
    @pytest.mark.parametrize("stage", ["voice", "sing", "render"])
    def test_stub_stages_fail_loudly_with_their_phase(self, stage, capsys):
        rc = main([stage])
        assert rc == 2
        assert "not implemented" in capsys.readouterr().out
        assert STAGES[stage][0] in ("P7", "P8", "P9")

    def test_musicxml_importer_is_a_declared_stub(self, tmp_path):
        with pytest.raises(NotImplementedError, match="P6.4"):
            score_from_musicxml(tmp_path / "x.musicxml")
