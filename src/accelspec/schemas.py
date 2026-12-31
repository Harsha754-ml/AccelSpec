"""Versioned data exchanged by the SDK and CLI."""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from accelspec.security import shareable_text

Text = Annotated[str, AfterValidator(shareable_text)]
Count = Annotated[int, Field(ge=0)]
FrameworkName = Literal["pytorch", "warp", "tensorflow", "jax"]
Status = Literal[
    "compatible",
    "incompatible",
    "warning",
    "unknown",
    "unsupported",
    "not_installed",
    "probe_failed",
]
SchemaVersion = Literal["1.0", "1.1"]
SCHEMA_VERSION: SchemaVersion = "1.1"


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)


class SystemInfo(Model):
    os: Text
    os_version: Text | None
    architecture: Text | None
    logical_processors: Count | None
    ram_total_bytes: Count | None
    ram_available_bytes: Count | None
    python_version: Text
    python_executable: Text | None
    environment: Literal["venv", "conda", "base"]


class GPU(Model):
    index: Count
    vendor: Literal["NVIDIA"] = "NVIDIA"
    name: Text
    driver_version: Text | None
    vram_total_mib: Count | None
    vram_used_mib: Count | None
    compute_capability: Text | None


class GPUDiscovery(Model):
    status: Literal["detected", "no_devices", "tool_not_found", "probe_failed"]
    devices: list[GPU]
    issue: Text | None = None
    unsupported_vendors: tuple[Literal["AMD", "Intel"], ...] = ("AMD", "Intel")


class PlatformAdapter(Model):
    vendor: Literal["AMD", "Intel"]
    name: Text | None
    pci_device_id: Annotated[str, Field(pattern=r"^[0-9a-f]{4}$")] | None


class PlatformInventory(Model):
    source: Literal["windows_display", "linux_pci"] | None
    status: Literal[
        "detected", "no_devices", "incomplete", "unsupported", "probe_failed"
    ]
    devices: list[PlatformAdapter]
    issue: Text | None = None


class CUDAInfo(Model):
    driver_cuda_support: Text | None
    toolkit_version: Text | None
    nvcc_detected: bool
    detection_source: Literal["PATH", "CUDA_PATH", "standard_install_location"] | None


class FrameworkInfo(Model):
    name: FrameworkName
    distribution: Text | None = None
    package_version: Text | None = None
    imported: bool | None = None
    runtime_version: Text | None = None
    runtime_source: Text | None = None
    gpu_available: bool | None = None
    gpu_execution: Literal["passed", "failed"] | None = None
    status: Literal["probed", "not_installed", "probe_failed", "unsupported"]
    issue: Text | None = None


class Diagnosis(Model):
    schema_version: SchemaVersion
    accelspec_version: Text
    system: SystemInfo
    gpus: GPUDiscovery
    cuda: CUDAInfo
    frameworks: list[FrameworkInfo]
    platform_adapters: PlatformInventory | None = None


class Finding(Model):
    subject: Text
    status: Status
    rule: Text
    evidence: dict[Text, Text | bool | int | None]
    explanation: Text
    recommendation: Text | None


class Manifest(Model):
    schema_version: SchemaVersion
    rules_version: Text
    environment: Diagnosis
    findings: list[Finding]


class Change(Model):
    field: str
    before: object
    after: object
    before_present: bool = True
    after_present: bool = True
