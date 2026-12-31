"""Optional framework metadata and isolated device probes."""

from importlib import metadata

from pydantic import ValidationError

from accelspec.collectors._process import run_probe, worker_command, worker_payload
from accelspec.schemas import FrameworkInfo, FrameworkName

_DISTRIBUTIONS: dict[FrameworkName, tuple[str, ...]] = {
    "pytorch": ("torch",),
    "warp": ("warp-lang",),
    "tensorflow": (
        "tensorflow",
        "tensorflow-cpu",
        "tensorflow-intel",
        "tensorflow-macos",
        "tf-nightly",
        "tf-nightly-cpu",
    ),
    "jax": ("jax",),
}
FRAMEWORK_TIMEOUT = 20


def detect_frameworks(*, verify_gpu: bool = False) -> list[FrameworkInfo]:
    """Probe supported frameworks installed in the current interpreter."""
    return [detect_framework(name, verify_gpu=verify_gpu) for name in _DISTRIBUTIONS]


def detect_framework(name: FrameworkName, *, verify_gpu: bool = False) -> FrameworkInfo:
    for distribution in _DISTRIBUTIONS[name]:
        try:
            version = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            continue
        except (OSError, ValueError):
            return FrameworkInfo(
                name=name,
                status="probe_failed",
                issue="Package metadata could not be read.",
            )
        break
    else:
        return FrameworkInfo(name=name, status="not_installed")

    arguments = (name, "--verify-gpu") if verify_gpu else (name,)
    probe = run_probe(
        worker_command(*arguments),
        timeout=FRAMEWORK_TIMEOUT,
        private_worker=True,
    )
    base = {"name": name, "distribution": distribution, "package_version": version}
    payload = worker_payload(probe)
    if payload is not None:
        try:
            return FrameworkInfo.model_validate({**payload, **base})
        except ValidationError:
            pass
    return FrameworkInfo.model_validate(
        {
            **base,
            "status": "probe_failed",
            "issue": probe.issue or "The worker did not return a valid result.",
        }
    )
