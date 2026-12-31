"""Collect system facts without host names or executable paths."""

import ctypes
import os
import platform
import sys
import sysconfig
from pathlib import Path

from accelspec.schemas import SystemInfo


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32),
        ("load", ctypes.c_uint32),
        ("total", ctypes.c_uint64),
        ("available", ctypes.c_uint64),
        ("page_total", ctypes.c_uint64),
        ("page_available", ctypes.c_uint64),
        ("virtual_total", ctypes.c_uint64),
        ("virtual_available", ctypes.c_uint64),
        ("extended_available", ctypes.c_uint64),
    ]


def _memory() -> tuple[int | None, int | None]:
    try:
        if sys.platform == "win32":
            state = _MemoryStatus()
            state.length = ctypes.sizeof(state)
            if ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx(
                ctypes.byref(state)
            ):
                return state.total, state.available
        if sys.platform == "linux":
            values = {}
            for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
                key, _, value = line.partition(":")
                if key in {"MemTotal", "MemAvailable"}:
                    values[key] = int(value.split()[0]) * 1024
            return values.get("MemTotal"), values.get("MemAvailable")
    except (OSError, ValueError, IndexError):
        pass
    return None, None


def collect_system() -> SystemInfo:
    total, available = _memory()
    try:
        os_version = platform.version()
    except OSError:
        os_version = None
    architecture: str | None = platform.machine()
    if not architecture and sys.platform == "win32":
        architecture = {"win-amd64": "AMD64", "win-arm64": "ARM64", "win32": "x86"}.get(
            sysconfig.get_platform()
        )
    executable = Path(sys.executable).name.lower()
    return SystemInfo(
        os=platform.system(),
        os_version=os_version or None,
        architecture=architecture or None,
        logical_processors=os.cpu_count(),
        ram_total_bytes=total,
        ram_available_bytes=available,
        python_version=platform.python_version(),
        python_executable=executable
        if executable
        in {"python", "python.exe", "python3", "python3.12", "pythonw.exe"}
        else None,
        environment="venv"
        if sys.prefix != sys.base_prefix
        else "conda"
        if (Path(sys.prefix) / "conda-meta").is_dir()
        else "base",
    )
