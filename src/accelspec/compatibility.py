"""Evaluate versioned rules against scoped observations."""

import json
from functools import lru_cache
from importlib.resources import files

from accelspec.schemas import Diagnosis, Finding, Status


@lru_cache(maxsize=1)
def _rules() -> tuple[str, dict[str, tuple[Status, str, str | None]]]:
    data = json.loads(
        files("accelspec").joinpath("_rules", "v1.json").read_text(encoding="utf-8")
    )
    return data["version"], data["rules"]


def rules_version() -> str:
    return _rules()[0]


def _finding(rule: str, subject: str, **evidence: str | bool | int | None) -> Finding:
    status, explanation, recommendation = _rules()[1][rule]
    return Finding(
        rule=rule,
        subject=subject,
        status=status,
        evidence=evidence,
        explanation=explanation,
        recommendation=recommendation,
    )


def validate(diagnosis: Diagnosis) -> list[Finding]:
    """Evaluate NVIDIA enumeration, CUDA compiler evidence and framework GPU visibility."""
    gpus = diagnosis.gpus
    cuda = diagnosis.cuda
    nvidia_rule = "partial" if gpus.status == "detected" and gpus.issue else gpus.status
    compiler_rule = (
        "detected"
        if cuda.toolkit_version
        else "unreadable"
        if cuda.nvcc_detected
        else "missing"
    )
    findings = [
        _finding(
            f"nvidia.{nvidia_rule}",
            "NVIDIA GPU enumeration",
            collector_status=gpus.status,
            gpu_count=len(gpus.devices)
            if gpus.status in {"detected", "no_devices"}
            else None,
            issue=gpus.issue,
        ),
        _finding(
            f"cuda.compiler.{compiler_rule}",
            "CUDA compiler and driver evidence",
            nvcc_detected=cuda.nvcc_detected,
            toolkit_version=cuda.toolkit_version,
            driver_cuda_support=cuda.driver_cuda_support,
            detection_source=cuda.detection_source,
        ),
    ]
    for framework in diagnosis.frameworks:
        rule = framework.status
        key = f"framework.{rule}"
        if rule == "probed":
            availability = {True: "true", False: "false", None: "unknown"}
            key += f".{availability[framework.gpu_available]}"
            if (
                framework.imported is True
                and framework.gpu_available is True
                and framework.gpu_execution is not None
            ):
                key = f"framework.execution.{framework.gpu_execution}"
        findings.append(
            _finding(
                key,
                framework.name,
                distribution=framework.distribution,
                package_version=framework.package_version,
                imported=framework.imported,
                runtime_version=framework.runtime_version,
                runtime_source=framework.runtime_source,
                gpu_available=framework.gpu_available,
                gpu_execution=framework.gpu_execution,
                issue=framework.issue,
            )
        )
    adapters = diagnosis.platform_adapters
    if adapters is None:
        for vendor in gpus.unsupported_vendors:
            findings.append(
                _finding(
                    "vendor.unsupported", f"{vendor} hardware inventory", vendor=vendor
                )
            )
    else:
        findings.append(
            _finding(
                f"adapters.{adapters.status}",
                "AMD and Intel display inventory",
                source=adapters.source,
                detected_count=len(adapters.devices)
                if adapters.status in {"detected", "no_devices"}
                else None,
                issue=adapters.issue,
            )
        )
    return findings
