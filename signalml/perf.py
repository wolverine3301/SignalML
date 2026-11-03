"""Wall-clock phase timers and the timing half of ``manifest report``.

Design: ``docs/notes/perf_instrumentation.md``. Per-song stage timings are stored as a
``timing`` key inside the stage's own section of ``songs/<id>/analysis.json``; this
module builds them (``Timer``) and reads them back (``timing_report``).

Telemetry must never be the thing that breaks a stage:

* ``SIGNALML_PERF=0`` turns every timer into a no-op whose ``split()`` is ``{}``.
* The timer's own bookkeeping never raises. Exceptions from the *timed code* still
  propagate untouched - only the timer's errors are swallowed.
* Stages keep their signatures and return values; timing only adds a ``timing`` key
  to the analysis section (a re-run replaces the section, so timings are replaced,
  never accumulated).
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

PERF_ENV = "SIGNALML_PERF"
TOTAL_KEY = "total"


def perf_enabled() -> bool:
    return os.environ.get(PERF_ENV, "1").strip().lower() not in {"0", "false", "off", "no"}


class Timer:
    """Accumulating phase timer: ``with t.phase("x")`` blocks with the same name sum."""

    def __init__(self, enabled: bool | None = None):
        self.enabled = perf_enabled() if enabled is None else enabled
        self._phases: dict[str, float] = {}
        self._start = time.perf_counter()

    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        return None  # never suppresses the stage's own exceptions

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        try:
            t0 = time.perf_counter()
        except Exception:  # pragma: no cover - telemetry must not raise
            t0 = None
        try:
            yield
        finally:
            try:
                if t0 is not None:
                    self._phases[name] = self._phases.get(name, 0.0) + (time.perf_counter() - t0)
            except Exception:  # pragma: no cover
                pass

    def split(self) -> dict[str, float]:
        """``{"total": s, <phase>: s, ...}`` in seconds (3 dp); ``{}`` when disabled."""
        if not self.enabled:
            return {}
        try:
            out = {TOTAL_KEY: round(time.perf_counter() - self._start, 3)}
            out.update({k: round(v, 3) for k, v in self._phases.items()})
            return out
        except Exception:  # pragma: no cover
            return {}


# -- reporting --------------------------------------------------------------


def _read_timings(data_root: Path, song_id: str) -> dict[str, dict[str, float]]:
    """``{section: timing}`` for one song; unreadable / malformed files yield ``{}``."""
    path = data_root / "songs" / song_id / "analysis.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, dict[str, float]] = {}
    if not isinstance(data, dict):
        return out
    for section, body in data.items():
        timing = body.get("timing") if isinstance(body, dict) else None
        if not isinstance(timing, dict):
            continue
        clean = {k: float(v) for k, v in timing.items()
                 if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if TOTAL_KEY in clean:
            out[section] = clean
    return out


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def timing_report(manifest: Any, *, slowest: int = 5) -> str:
    """Per-stage timing summary from analysis.json (manifest-driven, never a dir scan).

    Per stage: songs timed, wall total, median / p95 per song, realtime factor
    (audio-seconds per wall-second, from the manifest's durations), phase breakdown as
    a share of wall time, and the slowest songs.
    """
    data_root = Path(manifest.path).parent
    by_stage: dict[str, list[tuple[str, float, float | None, dict[str, float]]]] = {}
    for rec in manifest.records:
        for section, timing in _read_timings(data_root, rec.id).items():
            by_stage.setdefault(section, []).append(
                (rec.id, timing[TOTAL_KEY], rec.file.duration_sec, timing))

    lines = ["stage timings:"]
    if not by_stage:
        lines.append("  (none recorded - run a stage first; SIGNALML_PERF=0 disables timing)")
        return "\n".join(lines)

    for stage in sorted(by_stage):
        rows = by_stage[stage]
        totals = [r[1] for r in rows]
        wall = sum(totals)
        lines.append(f"\n  {stage}: {len(rows)} song(s), {wall:.1f} s wall, "
                     f"median {statistics.median(totals):.2f} s, p95 {_p95(totals):.2f} s")
        audio = [(r[1], r[2]) for r in rows if r[2]]
        audio_wall = sum(t for t, _ in audio)
        if audio and audio_wall > 0:
            lines.append(f"    realtime factor: {sum(a for _, a in audio) / audio_wall:.1f}x "
                         f"({len(audio)}/{len(rows)} song(s) with a known duration)")
        phases: dict[str, float] = {}
        for _, _, _, timing in rows:
            for name, sec in timing.items():
                if name != TOTAL_KEY:
                    phases[name] = phases.get(name, 0.0) + sec
        if phases and wall > 0:
            parts = [f"{n} {100 * s / wall:.0f}%"
                     for n, s in sorted(phases.items(), key=lambda kv: -kv[1])]
            lines.append("    phases: " + ", ".join(parts))
        top = sorted(rows, key=lambda r: -r[1])[:slowest]
        lines.append("    slowest: " + ", ".join(f"{r[0]} {r[1]:.2f} s" for r in top))
    return "\n".join(lines)
