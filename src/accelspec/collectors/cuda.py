"""Collect driver-reported CUDA support and compiler evidence separately."""

import json
import os
import re
from pathlib import Path

from accelspec.collectors._process import find_tool, run_probe
from accelspec.schemas import CUDAInfo


def detect_driver_cuda() -> str | None:
    executable = find_tool("nvidia-smi")
    if not executable:
        return None
    probe = run_probe([executable])
    if probe.issue:
        return None
    match = re.search(r"CUDA(?: UMD)? Version:\s*(\d+\.\d+(?:\.\d+)?)", probe.stdout)
    return match.group(1) if match else None


def find_nvcc() -> tuple[Path | None, str | None]:
    executable = find_tool("nvcc")
    if executable:
        return Path(executable), "PATH"

    filename = "nvcc.exe" if os.name == "nt" else "nvcc"
    cuda_path = os.environ.get("CUDA_PATH")
    if (
        cuda_path
        and Path(cuda_path).is_absolute()
        and not Path(cuda_path).drive.startswith("\\\\")
    ):
        candidate = Path(cuda_path) / "bin" / filename
        if candidate.is_file():
            return candidate, "CUDA_PATH"

    if os.name == "nt":
        root = (
            Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "NVIDIA GPU Computing Toolkit"
            / "CUDA"
        )
        pattern = "v*"
    else:
        root, pattern = Path("/usr/local"), "cuda*"

    directories = sorted(
        root.glob(pattern),
        key=lambda path: (tuple(map(int, re.findall(r"\d+", path.name))), path.name),
        reverse=True,
    )
    for directory in directories:
        candidate = directory / "bin" / filename
        if candidate.is_file():
            return candidate, "standard_install_location"
    return None, None


def collect_cuda() -> CUDAInfo:
    try:
        nvcc, source = find_nvcc()
    except OSError:
        nvcc, source = None, None
    probe = run_probe([str(nvcc), "--version"]) if nvcc else None
    match = (
        re.search(r"release\s+(\d+\.\d+)", probe.stdout)
        if probe is not None and not probe.issue
        else None
    )
    return CUDAInfo.model_validate(
        {
            "driver_cuda_support": detect_driver_cuda(),
            "toolkit_version": match.group(1) if match else None,
            "nvcc_detected": nvcc is not None,
            "detection_source": source,
        }
    )


def detect_cuda() -> dict[str, object]:
    """Return the collector dictionary with no inferred compatibility claim."""
    info = collect_cuda()
    return {
        **info.model_dump(),
        "nvcc_in_path": info.detection_source == "PATH",
        "compatibility": "unknown",
    }


if __name__ == "__main__":
    print(json.dumps(detect_cuda(), indent=2))
