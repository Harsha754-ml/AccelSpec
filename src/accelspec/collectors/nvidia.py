"""Read-only NVIDIA device inventory via nvidia-smi."""

import csv
import json
import re

from accelspec.collectors._process import find_tool, run_probe
from accelspec.schemas import GPU, GPUDiscovery

_FIELDS = "index,name,driver_version,memory.total,memory.used"
_UNAVAILABLE = {"", "N/A", "[N/A]", "[Not Supported]", "Not Supported"}


def _number(value: str) -> int | None:
    if value in _UNAVAILABLE:
        return None
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError("Invalid memory value")
    return int(value)


def parse_devices(output: str, *, with_capability: bool = True) -> GPUDiscovery:
    devices: list[GPU] = []
    indices: set[int] = set()
    malformed = False
    for line in output.splitlines():
        if not line.strip():
            continue
        try:
            row = [
                value.strip()
                for value in next(
                    csv.reader([line], skipinitialspace=True, strict=True)
                )
            ]
            if len(row) != (6 if with_capability else 5):
                raise ValueError("Unexpected GPU column count")
            index, name, driver, total, used = row[:5]
            if not re.fullmatch(r"[0-9]+", index) or not name or int(index) in indices:
                raise ValueError("Invalid GPU identity")
            capability = row[5] if with_capability else ""
            device = GPU(
                index=int(index),
                name=name,
                driver_version=driver
                if re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", driver)
                else None,
                vram_total_mib=_number(total),
                vram_used_mib=_number(used),
                compute_capability=capability
                if re.fullmatch(r"[0-9]+\.[0-9]+", capability)
                else None,
            )
            indices.add(device.index)
            devices.append(device)
        except (csv.Error, ValueError):
            malformed = True
    issue = "Some NVIDIA query rows could not be parsed." if malformed else None
    if devices:
        return GPUDiscovery(
            status="detected",
            devices=sorted(devices, key=lambda gpu: gpu.index),
            issue=issue,
        )
    if malformed:
        return GPUDiscovery(status="probe_failed", devices=[], issue=issue)
    return GPUDiscovery(
        status="probe_failed", devices=[], issue="The NVIDIA query returned no data."
    )


def discover_nvidia() -> GPUDiscovery:
    executable = find_tool("nvidia-smi")
    if not executable:
        return GPUDiscovery(
            status="tool_not_found",
            devices=[],
            issue="nvidia-smi was not found on PATH.",
        )
    command = [
        executable,
        f"--query-gpu={_FIELDS},compute_cap",
        "--format=csv,noheader,nounits",
    ]
    probe = run_probe(command)
    if probe.returncode == 2:
        command[1] = f"--query-gpu={_FIELDS}"
        probe = run_probe(command)
        with_capability = False
    else:
        with_capability = True
    if probe.stdout.strip().rstrip(".") == "No devices were found":
        return GPUDiscovery(status="no_devices", devices=[])
    if probe.issue:
        return GPUDiscovery(status="probe_failed", devices=[], issue=probe.issue)
    return parse_devices(probe.stdout, with_capability=with_capability)


def detect_nvidia() -> dict[str, object]:
    """Return the legacy collector dictionary."""
    result = discover_nvidia()
    return {
        "status": result.status,
        "devices": [device.model_dump() for device in result.devices],
        "nvcc_in_path": find_tool("nvcc") is not None,
        **({"error": result.issue} if result.issue else {}),
    }


if __name__ == "__main__":
    print(json.dumps(detect_nvidia(), indent=2))
