"""Coordinate collectors for the public SDK."""

from importlib.metadata import version

from accelspec.collectors.adapters import discover_platform_adapters
from accelspec.collectors.cuda import collect_cuda
from accelspec.collectors.nvidia import discover_nvidia
from accelspec.collectors.system import collect_system
from accelspec.frameworks import detect_frameworks
from accelspec.schemas import SCHEMA_VERSION, Diagnosis, GPUDiscovery


def get_version() -> str:
    return version("accelspec")


def discover_gpus() -> GPUDiscovery:
    """List NVIDIA GPUs visible to the management driver."""
    return discover_nvidia()


def diagnose(*, verify_gpu: bool = False) -> Diagnosis:
    """Collect a shareable snapshot of the current Python and GPU environment."""
    adapters = discover_platform_adapters()
    nvidia = discover_gpus()
    if adapters.status != "unsupported":
        nvidia.unsupported_vendors = ()
    return Diagnosis(
        schema_version=SCHEMA_VERSION,
        accelspec_version=get_version(),
        system=collect_system(),
        gpus=nvidia,
        cuda=collect_cuda(),
        frameworks=detect_frameworks(verify_gpu=verify_gpu),
        platform_adapters=adapters,
    )
