"""Public AccelSpec SDK."""

from accelspec.api import diagnose, discover_gpus, get_version
from accelspec.collectors.adapters import discover_platform_adapters
from accelspec.compatibility import validate
from accelspec.frameworks import detect_frameworks
from accelspec.manifests import compare_manifests, generate_manifest, load_manifest
from accelspec.profiles import WorkloadProfile, load_profile
from accelspec.reports import generate_report
from accelspec.requirements import evaluate_requirements

__all__ = [
    "WorkloadProfile",
    "compare_manifests",
    "detect_frameworks",
    "diagnose",
    "discover_gpus",
    "discover_platform_adapters",
    "evaluate_requirements",
    "generate_manifest",
    "generate_report",
    "get_version",
    "load_manifest",
    "load_profile",
    "validate",
]


def hello() -> str:
    return "Hello from accelspec!"
