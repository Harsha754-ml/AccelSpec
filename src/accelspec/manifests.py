"""Build, load, and compare versioned environment snapshots."""

from pathlib import Path
from typing import Any

from accelspec.api import diagnose
from accelspec.compatibility import rules_version, validate
from accelspec.schemas import SCHEMA_VERSION, Change, Diagnosis, Manifest


def generate_manifest(
    diagnosis: Diagnosis | None = None, *, verify_gpu: bool = False
) -> Manifest:
    """Capture an environment and the compatibility findings derived from it."""
    if diagnosis is not None and verify_gpu:
        raise ValueError("GPU execution checks require a live diagnosis.")
    environment = (
        diagnosis if diagnosis is not None else diagnose(verify_gpu=verify_gpu)
    )
    return Manifest(
        schema_version=SCHEMA_VERSION,
        rules_version=rules_version(),
        environment=environment,
        findings=validate(environment),
    )


def load_manifest(path: Path) -> Manifest:
    """Read a UTF-8 manifest and validate its schema version and fields."""
    if not path.is_file():
        raise ValueError("A manifest must be a regular local file.")
    with path.open("rb") as stream:
        data = stream.read(2_000_001)
    if len(data) > 2_000_000:
        raise ValueError("Manifest exceeds the 2 MB input limit.")
    return Manifest.model_validate_json(data.decode("utf-8-sig"))


def compare_manifests(before: Manifest, after: Manifest) -> list[Change]:
    """Compare stable facts, excluding current RAM availability and VRAM use."""
    exclude: dict[str, Any] = {
        "environment": {
            "system": {"ram_available_bytes"},
            "gpus": {"devices": {"__all__": {"vram_used_mib"}}},
        }
    }

    missing = object()

    def diff(left: object, right: object, path: str) -> list[Change]:
        if isinstance(left, dict) and isinstance(right, dict):
            return [
                change
                for key in sorted(left.keys() | right.keys())
                for change in diff(
                    left.get(key, missing),
                    right.get(key, missing),
                    f"{path}/{key.replace('~', '~0').replace('/', '~1')}",
                )
            ]
        if (
            isinstance(left, list)
            and isinstance(right, list)
            and len(left) == len(right)
        ):
            return [
                change
                for index, (old, new) in enumerate(zip(left, right, strict=True))
                for change in diff(old, new, f"{path}/{index}")
            ]
        if type(left) is type(right) and left == right:
            return []
        return [
            Change(
                field=path,
                before=None if left is missing else left,
                after=None if right is missing else right,
                before_present=left is not missing,
                after_present=right is not missing,
            )
        ]

    return diff(
        before.model_dump(mode="json", exclude=exclude),
        after.model_dump(mode="json", exclude=exclude),
        "",
    )
