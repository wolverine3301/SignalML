"""A6 timing instrumentation - offline, CPU-only (writer, report, re-run idempotency)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from signalml.cli import main
from signalml.config import active_profile
from signalml.manifest import Manifest, manifest_report, scan_directory
from signalml.perf import Timer, timing_report
from signalml.stages.clean import clean
from signalml.stages.features import features

DEV = active_profile("dev")


def _analysis(root, sid="sng_0001"):
    return json.loads((root / "songs" / sid / "analysis.json").read_text())


def _strip(section: dict) -> dict:
    return {k: v for k, v in section.items() if k not in {"timing", "date"}}


@pytest.fixture()
def data_root(tmp_path, make_wav):
    """Two scanned songs with fake separated stereo 44.1 kHz stems."""
    root = tmp_path / "dr"
    make_wav(root / "raw" / "a.wav", seconds=0.5)
    make_wav(root / "raw" / "b.wav", seconds=0.5, hz=330.0)
    manifest, _ = scan_directory(root)
    t = np.linspace(0, 1.5, int(1.5 * 44100), endpoint=False)
    y = (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    for rec in manifest.records:
        rec.status.separated = True
        manifest.upsert(rec)
        stems = root / "songs" / rec.id / "stems"
        stems.mkdir(parents=True)
        sf.write(str(stems / "vocals.wav"), np.stack([y, 0.8 * y], axis=1), 44100)
    manifest.save()
    return root


# -- Timer ------------------------------------------------------------------


def test_timer_accumulates_repeated_phases():
    with Timer(enabled=True) as t:
        for _ in range(3):
            with t.phase("loop"):
                pass
        with t.phase("other"):
            pass
    split = t.split()
    assert set(split) == {"total", "loop", "other"}
    assert split["total"] >= split["loop"] >= 0


def test_disabled_timer_is_a_noop(monkeypatch):
    monkeypatch.setenv("SIGNALML_PERF", "0")
    t = Timer()
    with t.phase("x"):
        pass
    assert t.split() == {}


def test_phase_does_not_swallow_the_stage_exception():
    t = Timer(enabled=True)
    with pytest.raises(ValueError, match="boom"):
        with t.phase("x"):
            raise ValueError("boom")
    assert "x" in t.split()  # time up to the failure is still recorded


# -- writer -----------------------------------------------------------------


def test_clean_and_features_write_timing(data_root):
    assert len(clean(data_root, profile=DEV).cleaned) == 2
    assert len(features(data_root, profile=DEV).featurized) == 2
    a = _analysis(data_root)
    assert {"total", "read", "process", "write"} <= set(a["clean"]["timing"])
    assert {"total", "read", "extract", "npz_write", "analysis"} <= set(a["features"]["timing"])
    assert all(v >= 0 for sec in ("clean", "features") for v in a[sec]["timing"].values())


def test_perf_off_writes_no_timing_and_same_outputs(data_root, monkeypatch):
    clean(data_root, profile=DEV)
    with_timing = _analysis(data_root)["clean"]
    wav = data_root / "songs" / "sng_0001" / "clean" / "vocals.wav"
    before = wav.read_bytes()

    monkeypatch.setenv("SIGNALML_PERF", "0")
    clean(data_root, profile=DEV, force=True)
    without = _analysis(data_root)["clean"]
    assert "timing" not in without and "timing" in with_timing
    assert _strip(without) == _strip(with_timing)
    assert wav.read_bytes() == before  # timing never changes stage outputs


# -- re-run idempotency -----------------------------------------------------


def test_rerun_skips_and_leaves_timings_alone(data_root):
    clean(data_root, profile=DEV)
    first = _analysis(data_root)["clean"]
    again = clean(data_root, profile=DEV)
    assert again.cleaned == [] and len(again.skipped) == 2
    assert _analysis(data_root)["clean"] == first


def test_force_rerun_replaces_timing_not_accumulates(data_root):
    clean(data_root, profile=DEV)
    clean(data_root, profile=DEV, force=True)
    clean(data_root, profile=DEV, force=True)
    a = _analysis(data_root)
    assert list(a) == ["clean"]
    # a replaced section holds ONE run: the phase sum cannot exceed that run's total
    t = a["clean"]["timing"]
    assert t["read"] + t["process"] + t["write"] <= t["total"] + 0.01


def test_timing_is_additive_to_other_sections(data_root):
    clean(data_root, profile=DEV)
    features(data_root, profile=DEV)
    a = _analysis(data_root)
    assert "timing" in a["clean"] and "timing" in a["features"]
    clean(data_root, profile=DEV, force=True)
    assert "timing" in _analysis(data_root)["features"]  # other stage untouched


# -- report -----------------------------------------------------------------


def test_report_shows_timings_only_on_request(data_root):
    clean(data_root, profile=DEV)
    manifest = Manifest.for_data_root(data_root)
    default = manifest_report(manifest)
    assert "stage timings" not in default
    out = manifest_report(manifest, timing=True)
    assert out.startswith(default)
    assert "stage timings:" in out and "clean: 2 song(s)" in out
    assert "phases:" in out and "read " in out and "slowest: sng_" in out
    assert "realtime factor:" in out  # manifest durations are known


def test_report_cli_timing_flag(data_root, capsys):
    clean(data_root, profile=DEV)
    features(data_root, profile=DEV)
    assert main(["manifest", "report", "--timing", "--data-root", str(data_root)]) == 0
    out = capsys.readouterr().out
    assert "clean: 2 song(s)" in out and "features: 2 song(s)" in out


def test_report_without_any_timing(data_root):
    out = timing_report(Manifest.for_data_root(data_root))
    assert "none recorded" in out


def test_report_tolerates_bad_analysis_files(data_root):
    clean(data_root, profile=DEV)
    (data_root / "songs" / "sng_0002" / "analysis.json").write_text("{not json", encoding="utf-8")
    out = timing_report(Manifest.for_data_root(data_root))
    assert "clean: 1 song(s)" in out  # the corrupt song is skipped, not fatal
