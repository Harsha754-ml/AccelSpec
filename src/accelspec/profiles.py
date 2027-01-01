"""Load versioned workload requirements from local TOML files."""

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from accelspec.requirements import _FRAMEWORKS, _parse_framework
from accelspec.schemas import FrameworkName

_MAX_PROFILE_BYTES = 65_536
_RequirementField = Literal["require_framework", "require_gpu", "require_verified_gpu"]


@dataclass(frozen=True)
class WorkloadProfile:
    """Version 1.0 workload profile with canonical framework names."""

    schema_version: Literal["1.0"] = "1.0"
    require_framework: tuple[FrameworkName, ...] = ()
    require_gpu: tuple[FrameworkName, ...] = ()
    require_verified_gpu: tuple[FrameworkName, ...] = ()


def _read_names(value: object, field: _RequirementField) -> tuple[FrameworkName, ...]:
    if not isinstance(value, list) or any(name not in _FRAMEWORKS for name in value):
        raise ValueError(
            f"{field} must be an array of canonical framework names "
            f"({', '.join(_FRAMEWORKS)})."
        )
    return tuple(
        _parse_framework(name, verified=field == "require_verified_gpu")
        for name in value
    )


def load_profile(path: Path) -> WorkloadProfile:
    """Load a UTF-8 TOML profile of at most 64 KiB.

    Raise ValueError for invalid content and OSError for file access failures.
    Loading a profile performs no diagnostics or GPU execution.
    """
    if not path.is_file():
        raise ValueError("A workload profile must be a regular file.")
    with path.open("rb") as stream:
        data = stream.read(_MAX_PROFILE_BYTES + 1)
    if len(data) > _MAX_PROFILE_BYTES:
        raise ValueError("Workload profile exceeds the 64 KiB input limit.")
    try:
        profile = tomllib.loads(data.decode("utf-8"))
    except (ValueError, RecursionError):
        raise ValueError("Workload profile must contain valid UTF-8 TOML.") from None

    if profile.get("schema_version") != "1.0":
        raise ValueError('Workload profile requires schema_version = "1.0".')
    if profile.keys() - {
        "schema_version",
        "require_framework",
        "require_gpu",
        "require_verified_gpu",
    }:
        raise ValueError(
            "Unknown workload profile field. Use schema_version, require_framework, "
            "require_gpu, and require_verified_gpu."
        )
    return WorkloadProfile(
        require_framework=_read_names(
            profile.get("require_framework", []), "require_framework"
        ),
        require_gpu=_read_names(profile.get("require_gpu", []), "require_gpu"),
        require_verified_gpu=_read_names(
            profile.get("require_verified_gpu", []), "require_verified_gpu"
        ),
    )
