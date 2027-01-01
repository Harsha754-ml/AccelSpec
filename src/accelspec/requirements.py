"""Evaluate explicit workload requirements using recorded observations."""

from collections.abc import Iterable
from typing import Literal, cast, get_args

from accelspec.schemas import Diagnosis, Finding, FrameworkInfo, FrameworkName, Manifest

_FRAMEWORKS = get_args(FrameworkName)
_VERIFIED_FRAMEWORKS = ("pytorch", "warp")
_Requirement = Literal["framework", "gpu", "verified_gpu"]

_SUCCESS: dict[_Requirement, str] = {
    "framework": "The framework was installed, imported, and successfully probed.",
    "gpu": "The framework reported at least one visible GPU.",
    "verified_gpu": "The framework passed a GPU correctness check.",
}
_FAILURE: dict[_Requirement, tuple[str, str]] = {
    "framework": (
        "A successful import and framework probe are required.",
        "Check the package import and device query in the target Python environment.",
    ),
    "gpu": (
        "The probe did not establish GPU visibility.",
        "Check the framework build, driver, and device visibility in the target environment.",
    ),
    "verified_gpu": (
        "The probe did not record a passing GPU correctness check.",
        "Check the framework and driver, then capture fresh evidence with --verify-gpu.",
    ),
}


def _parse_framework(name: str, *, verified: bool = False) -> FrameworkName:
    if name not in _FRAMEWORKS:
        raise ValueError(
            f"Unknown framework {name!r}. Choose from {', '.join(_FRAMEWORKS)}."
        )
    if verified and name not in _VERIFIED_FRAMEWORKS:
        raise ValueError(
            f"GPU execution verification is unsupported for {name}. "
            f"Use {', '.join(_VERIFIED_FRAMEWORKS)} for execution checks "
            "or --require-gpu for device visibility."
        )
    return cast(FrameworkName, name)


def _evaluate(
    kind: _Requirement, name: FrameworkName, observations: list[FrameworkInfo]
) -> Finding:
    observation = observations[0] if len(observations) == 1 else None
    explanation, recommendation = _FAILURE[kind]
    passed = False
    if observation is None:
        explanation = (
            "Multiple observations make the framework evidence ambiguous."
            if observations
            else "The snapshot contains no observation for this framework."
        )
        recommendation = "Capture a fresh diagnostic in the target Python environment."
    elif observation.status == "not_installed":
        explanation = "The required framework package was not found."
        recommendation = "Install the framework in the target Python environment."
    elif observation.status == "probed" and observation.imported is True:
        if kind == "framework":
            passed = True
        elif kind == "gpu":
            passed = observation.gpu_available is True
        else:
            passed = (
                observation.gpu_available is True
                and observation.gpu_execution == "passed"
            )
    return Finding(
        rule=f"requirement.{kind}",
        subject=name,
        status="compatible" if passed else "incompatible",
        evidence={
            "observation_count": len(observations),
            "probe_status": observation.status if observation else None,
            "distribution": observation.distribution if observation else None,
            "package_version": observation.package_version if observation else None,
            "imported": observation.imported if observation else None,
            "gpu_available": observation.gpu_available if observation else None,
            "gpu_execution": observation.gpu_execution if observation else None,
            "issue": observation.issue if observation else None,
        },
        explanation=_SUCCESS[kind] if passed else explanation,
        recommendation=None if passed else recommendation,
    )


def evaluate_requirements(
    source: Diagnosis | Manifest,
    *,
    require_framework: Iterable[FrameworkName] = (),
    require_gpu: Iterable[FrameworkName] = (),
    require_verified_gpu: Iterable[FrameworkName] = (),
) -> list[Finding]:
    """Return one finding per distinct requirement, without collecting new evidence.

    Invalid framework names and unsupported verification requests raise ValueError.
    Findings are ordered by requirement kind and then by framework name.
    """
    diagnosis = source.environment if isinstance(source, Manifest) else source
    observations: dict[FrameworkName, list[FrameworkInfo]] = {}
    for framework in diagnosis.frameworks:
        observations.setdefault(framework.name, []).append(framework)

    groups: tuple[tuple[_Requirement, Iterable[FrameworkName]], ...] = (
        ("framework", require_framework),
        ("gpu", require_gpu),
        ("verified_gpu", require_verified_gpu),
    )
    return [
        _evaluate(kind, name, observations.get(name, []))
        for kind, names in groups
        for name in sorted(
            {_parse_framework(raw, verified=kind == "verified_gpu") for raw in names}
        )
    ]
