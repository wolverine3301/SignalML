"""D5 / Q11 — the audio-profile contract is enforced, not just recorded.

A wrong-profile artifact (a ``dev`` 22.05 kHz clean stem in a ``prod`` 44.1 kHz
dataset, a mislabelled file, a profile edited after the artifact was made) must hit an
explicit ``ProfileMismatchError``. CPU-only and offline: all audio is a synthetic sine
generated into ``tmp_path``; singer names are invented.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from signalml.config import (
    ProfileMismatchError,
    active_profile,
    contract_mismatches,
    require_profile,
    require_sample_rate,
    require_trainer_contract,
)
from signalml.manifest import scan_directory
from signalml.stages.common import song_dir, update_analysis
from signalml.stages.dataset import (
    AUDIO_CONTRACT_NAME,
    DatasetRecipe,
    SegmentationCfg,
    build,
)
from signalml.stages.features import (
    FeaturesConfig,
    check_features_npz,
    extract_features,
    save_features_npz,
)
from signalml.train.runner import _profile_problems

DEV = active_profile("dev")
PROD = active_profile("prod")

PHONES = [
    {"ph": "ʃ", "start": 0.5, "end": 0.8, "word": "shine", "stress": None},
    {"ph": "aj", "start": 0.8, "end": 1.2, "word": "shine", "stress": None},
    {"ph": "n", "start": 1.25, "end": 1.6, "word": "shine", "stress": None},
]
SEG = SegmentationCfg(split_gap_sec=0.4, min_clip_sec=0.5, max_clip_sec=15.0,
                      pad_sec=0.15, inner_sp_min_sec=0.05)


def _sine(path: Path, sr: int, seconds: float = 3.0, hz: float = 220.0) -> None:
    t = np.linspace(0, seconds, int(seconds * sr), endpoint=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), (0.5 * np.sin(2 * np.pi * hz * t)).astype(np.float32), sr)


def _song(root: Path, singer: str, *, wav_sr: int, label: str, contract: dict | None = None,
          hz: float = 220.0) -> str:
    """A cleaned+aligned song whose clean wav is at ``wav_sr`` but *labelled* ``label``."""
    _sine(root / "raw" / f"{singer}.wav", 22050, 1.0, hz)
    manifest, new = scan_directory(root, language="en", gender="F", singer=singer)
    rec = new[0]
    rec.status.separated = rec.status.cleaned = rec.status.aligned = True
    rec.quality.align_score = 0.9
    rec.meta.license_note = "invented test corpus"
    manifest.upsert(rec)
    manifest.save()
    sdir = song_dir(root, rec.id)
    _sine(sdir / "clean" / "vocals.wav", wav_sr)
    info: dict = {"profile": label}
    if contract is not None:
        info["audio_contract"] = contract
    update_analysis(sdir, "clean", info)
    (sdir / "align").mkdir(parents=True, exist_ok=True)
    (sdir / "align" / "phones.json").write_text(json.dumps({
        "phone_set": "mfa_ipa/en_v1", "aligner": "mfa", "language": "en",
        "phones": PHONES}, ensure_ascii=False), encoding="utf-8")
    return rec.id


def _recipe(profile: str, name: str = "contract") -> DatasetRecipe:
    return DatasetRecipe.model_validate({
        "name": name, "trainer": "acoustic", "profile": profile,
        "filters": {"min_align_score": 0.8}, "segmentation": SEG.model_dump(),
        "test_clips_per_speaker": 1,
    })


PROD_CLEAN = {"sample_rate": 44100, "mono": True}


# ------------------------------------------------------------------ the validators


def test_require_profile_accepts_a_matching_record():
    require_profile("prod", PROD, artifact="x", recorded_contract=PROD.contract())


def test_require_profile_refuses_an_unlabelled_artifact():
    with pytest.raises(ProfileMismatchError, match="records no audio profile"):
        require_profile(None, PROD, artifact="x")


def test_require_profile_names_both_profiles():
    with pytest.raises(ProfileMismatchError, match=r"made under 'dev'.*used under 'prod'"):
        require_profile("dev", PROD, artifact="x")


def test_require_profile_catches_a_profile_edited_since():
    stale = {**PROD.contract(), "n_mels": 80}
    with pytest.raises(ProfileMismatchError, match="n_mels 80 != 128"):
        require_profile("prod", PROD, artifact="x", recorded_contract=stale)
    # a clean-stage record only holds the numbers that shape clean audio
    require_profile("prod", PROD, artifact="x", recorded_contract={"sample_rate": 44100})


def test_require_sample_rate_reports_measured_vs_expected():
    require_sample_rate(44100, PROD, artifact="x")
    with pytest.raises(ProfileMismatchError, match=r"22050 Hz.*expects 44100 Hz"):
        require_sample_rate(22050, PROD, artifact="x")


def test_contract_fmax_is_effective():
    # dev has no fmax: it must compare as Nyquist, matching the trainer's concrete value
    assert DEV.contract()["fmax"] == DEV.sample_rate / 2
    assert contract_mismatches({"fmax": None, "sample_rate": 22050}, DEV) == []


def test_trainer_contract_must_match_the_named_profile_exactly():
    cfg = {"audio_sample_rate": 44100, "audio_num_mel_bins": 128, "hop_size": 512,
           "fft_size": 2048, "win_size": 2048, "fmax": 16000}
    require_trainer_contract(cfg, PROD, artifact="cfg")
    with pytest.raises(ProfileMismatchError, match="audio_sample_rate 44100 != 22050"):
        require_trainer_contract(cfg, DEV, artifact="cfg")


# ------------------------------------------------------------------ dataset build


def test_dev_artifact_mixed_into_a_prod_dataset_is_an_error(tmp_path):
    """The headline case: one 22.05 kHz dev song among 44.1 kHz prod songs."""
    root = tmp_path / "dr"
    _song(root, "wren", wav_sr=44100, label="prod", contract=PROD_CLEAN, hz=200.0)
    stray = _song(root, "tarn", wav_sr=22050, label="dev",
                  contract={"sample_rate": 22050, "mono": True}, hz=300.0)

    with pytest.raises(ProfileMismatchError) as err:
        build(root, recipe=_recipe("prod"))

    msg = str(err.value)
    assert stray in msg and "made under 'dev'" in msg and "used under 'prod'" in msg
    assert "clean --profile prod --force" in msg  # says how to fix it
    assert not (root / "datasets").exists(), "a refused build must write nothing"


def test_prod_songs_alone_build_and_the_dataset_records_its_profile(tmp_path):
    root = tmp_path / "dr"
    _song(root, "wren", wav_sr=44100, label="prod", contract=PROD_CLEAN)
    summary = build(root, recipe=_recipe("prod"))
    assert summary.clips >= 1 and not summary.profile_mismatches

    record = json.loads((summary.out_dir / AUDIO_CONTRACT_NAME).read_text("utf-8"))
    assert record["profile"] == "prod" and record["sample_rate"] == 44100
    assert record["hop_length"] == 512 and record["fmax"] == 16000
    for wav in summary.out_dir.rglob("*.wav"):
        assert sf.info(str(wav)).samplerate == 44100


def test_a_mislabelled_wav_is_caught_by_its_header(tmp_path):
    """analysis.json says prod; the audio is 22.05 kHz. The label alone proves nothing."""
    root = tmp_path / "dr"
    _song(root, "wren", wav_sr=22050, label="prod", contract=PROD_CLEAN)
    with pytest.raises(ProfileMismatchError, match=r"22050 Hz but profile 'prod' expects 44100"):
        build(root, recipe=_recipe("prod"))


def test_a_song_with_no_recorded_profile_is_refused(tmp_path):
    root = tmp_path / "dr"
    sid = _song(root, "wren", wav_sr=44100, label="prod", contract=PROD_CLEAN)
    path = song_dir(root, sid) / "analysis.json"
    data = json.loads(path.read_text("utf-8"))
    del data["clean"]["profile"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ProfileMismatchError, match="records no audio profile"):
        build(root, recipe=_recipe("prod"))


def test_a_clean_record_from_an_edited_profile_is_refused(tmp_path):
    root = tmp_path / "dr"
    _song(root, "wren", wav_sr=44100, label="prod",
          contract={"sample_rate": 48000, "mono": True})
    with pytest.raises(ProfileMismatchError, match="sample_rate 48000 != 44100"):
        build(root, recipe=_recipe("prod"))


def test_songs_that_would_be_skipped_anyway_do_not_trip_the_check(tmp_path):
    """Only songs that would otherwise enter the dataset can poison it."""
    root = tmp_path / "dr"
    _song(root, "wren", wav_sr=44100, label="prod", contract=PROD_CLEAN, hz=200.0)
    low = _song(root, "tarn", wav_sr=22050, label="dev", hz=300.0)
    manifest, _ = scan_directory(root)
    rec = next(r for r in manifest.records if r.id == low)
    rec.quality.align_score = 0.1  # filtered out on quality before the profile check
    manifest.upsert(rec)
    manifest.save()
    summary = build(root, recipe=_recipe("prod"))
    assert low in summary.skipped and summary.clips >= 1


# ------------------------------------------------------------------ artifacts record it


def test_clean_records_the_numbers_behind_the_profile_name(tmp_path, make_wav):
    from signalml.stages.clean import clean

    root = tmp_path / "dr"
    make_wav(root / "raw" / "song.wav", seconds=0.5)
    manifest, _ = scan_directory(root)
    rec = manifest.records[0]
    rec.status.separated = True
    manifest.upsert(rec)
    manifest.save()
    stems = song_dir(root, rec.id) / "stems"
    _sine(stems / "vocals.wav", 44100, 1.0)

    assert clean(root, profile=PROD).cleaned == [rec.id]
    block = json.loads((song_dir(root, rec.id) / "analysis.json").read_text("utf-8"))["clean"]
    assert block["profile"] == "prod"
    assert block["audio_contract"] == {"sample_rate": 44100, "mono": True}


def _npz(tmp_path: Path, profile) -> Path:
    y = (0.3 * np.sin(2 * np.pi * 220 * np.arange(profile.sample_rate) / profile.sample_rate)
         ).astype(np.float32)
    cfg = FeaturesConfig()
    feats = extract_features(y, profile.sample_rate, profile, cfg)
    path = tmp_path / f"{profile.name}.npz"
    save_features_npz(path, feats, profile=profile, cfg=cfg)
    return path


def test_features_npz_records_every_mel_number_and_validates(tmp_path):
    path = _npz(tmp_path, PROD)
    with np.load(str(path), allow_pickle=False) as z:
        assert str(z["profile"]) == "prod"
        assert int(z["n_fft"]) == 2048 and float(z["fmax"]) == 16000
    check_features_npz(path, PROD)  # no error
    with pytest.raises(ProfileMismatchError, match="made under 'prod', used under 'dev'"):
        check_features_npz(path, DEV)


def test_features_npz_made_under_dev_is_refused_by_prod(tmp_path):
    with pytest.raises(ProfileMismatchError, match="made under 'dev', used under 'prod'"):
        check_features_npz(_npz(tmp_path, DEV), PROD)


def test_features_npz_with_a_tampered_number_is_refused(tmp_path):
    path = _npz(tmp_path, PROD)
    with np.load(str(path), allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    data["n_mels"] = np.array(80)
    np.savez(str(path), **data)
    with pytest.raises(ProfileMismatchError, match="n_mels 80 != 128"):
        check_features_npz(path, PROD)


# ------------------------------------------------------------------ train preflight


def _trainer_cfg(profile) -> dict:
    return {"audio_sample_rate": profile.sample_rate, "audio_num_mel_bins": profile.n_mels,
            "hop_size": profile.hop_length, "fft_size": profile.n_fft,
            "win_size": profile.win_length, "fmax": profile.contract()["fmax"]}


def _dataset_dir(tmp_path: Path, profile) -> Path:
    d = tmp_path / "datasets" / "x"
    d.mkdir(parents=True)
    (d / AUDIO_CONTRACT_NAME).write_text(json.dumps(
        {"schema": "signalml-audio-contract/0.1", **profile.contract()}), encoding="utf-8")
    return d


def test_train_accepts_a_config_that_matches_its_recorded_profile(tmp_path):
    assert _profile_problems(_trainer_cfg(PROD), _dataset_dir(tmp_path, PROD)) == []


def test_train_refuses_a_dev_dataset_whose_config_says_prod(tmp_path):
    """The numbers match *a* profile (prod) but not the one the dataset claims (dev)."""
    problems = _profile_problems(_trainer_cfg(PROD), _dataset_dir(tmp_path, DEV))
    assert len(problems) == 1 and "audio_sample_rate 44100 != 22050" in problems[0]


def test_train_refuses_a_dataset_built_under_a_since_edited_profile(tmp_path):
    d = _dataset_dir(tmp_path, PROD)
    rec = json.loads((d / AUDIO_CONTRACT_NAME).read_text("utf-8"))
    rec["hop_length"] = 256  # as if audio.yaml's prod hop changed after the build
    (d / AUDIO_CONTRACT_NAME).write_text(json.dumps(rec), encoding="utf-8")
    problems = _profile_problems(_trainer_cfg(PROD), d)
    assert len(problems) == 1 and "hop_length 256 != 512" in problems[0]


def test_train_legacy_dataset_without_a_record_is_still_checked(tmp_path):
    d = tmp_path / "legacy"
    d.mkdir()
    assert _profile_problems(_trainer_cfg(PROD), d) == []
    bad = {**_trainer_cfg(PROD), "hop_size": 441}
    assert "matches no profile" in _profile_problems(bad, d)[0]


# ------------------------------------------------------------------ no literal rates


def test_no_literal_sample_rate_in_signalml():
    """CLAUDE.md: never literal sample rates in code — read the active profile."""
    banned = {22050, 44100}
    root = Path(__file__).resolve().parent.parent / "signalml"
    offenders = []
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and type(node.value) is int \
                    and node.value in banned:
                offenders.append(f"{path.relative_to(root.parent)}:{node.lineno}")
    assert not offenders, f"literal profile sample rates (use active_profile()): {offenders}"
