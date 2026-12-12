"""Shared helpers for stage jobs (per-song directories, analysis.json)."""

from __future__ import annotations

import json
import os
from pathlib import Path


def song_dir(data_root: str | Path, song_id: str) -> Path:
    return Path(data_root) / "songs" / song_id


def update_analysis(directory: str | Path, section: str, payload: dict) -> Path:
    """Merge one stage's section into ``<song_dir>/analysis.json`` (atomic write)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "analysis.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[section] = payload
    _write_analysis(path, data)
    return path


def _write_analysis(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# analysis.json section of an `align --variant <name>` output: "align.<name>"
VARIANT_SECTION_PREFIX = "align."


def mark_variants_stale(directory: str | Path, reason: str) -> list[str]:
    """Flag every alignment *variant* of a song as stale; returns the sections flagged.

    Call this wherever the main alignment is invalidated (the manifest's ``aligned``
    flag reset because the audio or the lyrics changed). The main alignment's validity
    *is* that flag, but a variant never touches the manifest, so its ``align.<name>``
    section carries the verdict instead - without it, ``phones.<name>.json`` stays on
    disk and keeps feeding datasets labels for audio or lyrics that no longer exist.
    Re-running the variant rewrites its section, which clears the flag.
    """
    path = Path(directory) / "analysis.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    flagged = [key for key, section in data.items()
               if key.startswith(VARIANT_SECTION_PREFIX) and isinstance(section, dict)
               and not section.get("stale")]
    for key in flagged:
        data[key]["stale"] = reason
    if flagged:
        _write_analysis(path, data)
    return flagged


def variant_is_stale(analysis: dict, variant: str) -> bool:
    """True when ``mark_variants_stale`` flagged this variant's alignment."""
    section = analysis.get(f"{VARIANT_SECTION_PREFIX}{variant}")
    return isinstance(section, dict) and bool(section.get("stale"))
