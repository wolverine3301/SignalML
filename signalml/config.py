"""Audio-profile configuration (OPEN_QUESTIONS Q11).

All audio/spectrogram parameters live in ``configs/audio.yaml`` as named profiles
(``dev`` = 22.05 kHz fast testing, ``prod`` = 44.1 kHz training). The active profile is
chosen per run: explicit argument > ``SIGNALML_AUDIO_PROFILE`` env var > YAML default.
Artifacts must record the profile that produced them; profiles never mix within a
dataset or checkpoint (docs/PIPELINE_AND_CONTRACTS.md).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

_REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = _REPO_ROOT / "configs"
DEFAULT_AUDIO_YAML = CONFIGS_DIR / "audio.yaml"
ENV_PROFILE = "SIGNALML_AUDIO_PROFILE"


@dataclass(frozen=True)
class AudioConfig:
    """Typed carrier for load/save parameters (passed into audio functions)."""

    sample_rate: int
    mono: bool = True


@dataclass(frozen=True)
class SpectrogramConfig:
    """Typed carrier for STFT/mel parameters (passed into feature functions)."""

    n_fft: int
    hop_length: int
    win_length: int
    n_mels: int
    fmax: float | None = None


class AudioProfile(BaseModel):
    """One named audio parameterization from ``configs/audio.yaml``."""

    name: str = ""
    sample_rate: int
    mono: bool = True
    n_fft: int
    hop_length: int
    win_length: int
    n_mels: int
    fmax: float | None = None

    def audio_config(self) -> AudioConfig:
        return AudioConfig(sample_rate=self.sample_rate, mono=self.mono)

    def contract(self) -> dict[str, Any]:
        """Every parameter that defines this profile, as recorded into artifacts.

        ``fmax`` is the *effective* value (None means Nyquist), so a recorded contract
        compares equal to the trainer config's ``fmax`` key, which is always concrete.
        """
        return {
            "profile": self.name,
            "sample_rate": self.sample_rate,
            "mono": self.mono,
            "n_fft": self.n_fft,
            "hop_length": self.hop_length,
            "win_length": self.win_length,
            "n_mels": self.n_mels,
            "fmax": self.fmax if self.fmax is not None else self.sample_rate / 2,
        }

    def spectrogram_config(self) -> SpectrogramConfig:
        return SpectrogramConfig(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            n_mels=self.n_mels,
            fmax=self.fmax,
        )


class AudioProfiles(BaseModel):
    default_profile: str
    profiles: dict[str, AudioProfile]


def load_audio_profiles(path: str | Path = DEFAULT_AUDIO_YAML) -> AudioProfiles:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = AudioProfiles.model_validate(raw)
    for name, profile in cfg.profiles.items():
        profile.name = name
    if cfg.default_profile not in cfg.profiles:
        raise ValueError(
            f"default_profile {cfg.default_profile!r} not among profiles "
            f"{sorted(cfg.profiles)} in {path}"
        )
    return cfg


def active_profile(
    name: str | None = None, path: str | Path = DEFAULT_AUDIO_YAML
) -> AudioProfile:
    """Resolve the active profile: explicit arg > env var > YAML default."""
    cfg = load_audio_profiles(path)
    resolved = name or os.environ.get(ENV_PROFILE) or cfg.default_profile
    if resolved not in cfg.profiles:
        raise KeyError(
            f"Unknown audio profile {resolved!r}; available: {sorted(cfg.profiles)}"
        )
    return cfg.profiles[resolved]


# ------------------------------------------------------------------ profile contract
#
# Mel/audio parameters that disagree between stages corrupt training with no error
# (D5, CLAUDE.md "Audio profiles"). The profile *name* alone is not enough evidence:
# a file can be labelled ``prod`` and hold 22.05 kHz audio, and ``audio.yaml`` can be
# edited after an artifact was made. So every check below compares *measured or
# recorded numbers* against the active profile's current numbers, and says which side
# is which. All raise ``ProfileMismatchError`` (a ``ValueError``, so batch stages that
# catch per-song failures keep working).

# trainer-config key (DiffSinger) -> AudioProfile attribute
TRAINER_CONTRACT_KEYS: dict[str, str] = {
    "audio_sample_rate": "sample_rate",
    "audio_num_mel_bins": "n_mels",
    "hop_size": "hop_length",
    "fft_size": "n_fft",
    "win_size": "win_length",
    "fmax": "fmax",
}


class ProfileMismatchError(ValueError):
    """An artifact's audio profile disagrees with the profile it is being used under."""


def _effective(contract: Mapping[str, Any], key: str) -> Any:
    if key == "fmax" and contract.get(key) is None:
        return contract["sample_rate"] / 2
    return contract.get(key)


def contract_mismatches(
    recorded: Mapping[str, Any], expected: AudioProfile,
    keys: tuple[str, ...] = ("sample_rate", "mono", "n_fft", "hop_length",
                             "win_length", "n_mels", "fmax"),
) -> list[str]:
    """Human-readable differences between a recorded contract and ``expected``.

    Keys absent from ``recorded`` are skipped (a partial record can only be held to
    what it says); use :func:`require_profile` to insist that a profile was recorded.
    """
    want = expected.contract()
    out = []
    for key in keys:
        if key not in recorded:
            continue
        got = _effective(recorded, key) if key == "fmax" and recorded[key] is None \
            else recorded[key]
        if got != want[key]:
            out.append(f"{key} {got!r} != {want[key]!r}")
    return out


def require_profile(
    recorded_profile: str | None,
    expected: AudioProfile,
    *,
    artifact: str | Path,
    recorded_contract: Mapping[str, Any] | None = None,
    keys: tuple[str, ...] | None = None,
    fix: str = "",
) -> None:
    """Fail loudly unless an artifact's recorded profile matches ``expected``.

    ``recorded_profile`` is the artifact's profile name (None = it recorded none, which
    is refused: an unlabelled artifact cannot be proven safe). ``recorded_contract``,
    when the artifact kept one, is also compared number by number against the profile's
    *current* values in ``audio.yaml`` — that is what catches a yaml edited after the
    artifact was made. ``keys`` limits which numbers count (default: all of them).
    """
    where = f"{artifact}: "
    suffix = f" ({fix})" if fix else ""
    if recorded_profile is None:
        raise ProfileMismatchError(
            f"{where}records no audio profile, so it cannot be shown to match "
            f"{expected.name!r} ({expected.sample_rate} Hz){suffix}")
    if recorded_profile != expected.name:
        raise ProfileMismatchError(
            f"{where}audio profile mismatch: made under {recorded_profile!r}, used "
            f"under {expected.name!r} ({expected.sample_rate} Hz). Profiles never mix "
            f"within a dataset or checkpoint{suffix}")
    if recorded_contract is not None:
        diffs = contract_mismatches(
            recorded_contract, expected, *([keys] if keys else []))
        if diffs:
            raise ProfileMismatchError(
                f"{where}recorded under profile {expected.name!r} but its numbers "
                f"disagree with configs/audio.yaml now: {'; '.join(diffs)} — the "
                f"profile was edited after this artifact was made{suffix}")


def require_sample_rate(
    sample_rate: int, expected: AudioProfile, *, artifact: str | Path, fix: str = ""
) -> None:
    """Fail unless measured audio (a file header) is at ``expected``'s sample rate."""
    if int(sample_rate) != expected.sample_rate:
        suffix = f" ({fix})" if fix else ""
        raise ProfileMismatchError(
            f"{artifact}: profile mismatch: the audio is {int(sample_rate)} Hz but "
            f"profile {expected.name!r} expects {expected.sample_rate} Hz{suffix}")


def require_trainer_contract(
    config: Mapping[str, Any], expected: AudioProfile, *, artifact: str | Path
) -> None:
    """Fail unless a generated trainer config carries exactly ``expected``'s numbers.

    Keys the config does not set are skipped (the vendored base config fills them).
    """
    diffs = []
    want = expected.contract()
    for key, attr in TRAINER_CONTRACT_KEYS.items():
        if key not in config:
            continue
        if config[key] != want[attr]:
            diffs.append(f"{key} {config[key]!r} != {want[attr]!r}")
    if diffs:
        raise ProfileMismatchError(
            f"{artifact}: the trainer config disagrees with profile "
            f"{expected.name!r}: {'; '.join(diffs)} — rebuild the dataset under this "
            f"profile")
