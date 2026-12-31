"""Experimental AMD and Intel display inventory via read-only OS interfaces."""

import ctypes
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Literal

from accelspec.schemas import PlatformAdapter, PlatformInventory

_VENDORS: dict[str, Literal["AMD", "Intel"]] = {"1002": "AMD", "8086": "Intel"}
_PCI_ID = re.compile(r"PCI\\VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})(?:&|$)", re.IGNORECASE)


class _DisplayDevice(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32),
        ("name", ctypes.c_wchar * 32),
        ("description", ctypes.c_wchar * 128),
        ("flags", ctypes.c_uint32),
        ("identifier", ctypes.c_wchar * 128),
        ("registry_key", ctypes.c_wchar * 128),
    ]


def _windows_rows() -> Iterator[tuple[str, str, str]]:
    if sys.platform != "win32":
        raise OSError("Windows display enumeration requires Windows.")
    query = ctypes.WinDLL("user32").EnumDisplayDevicesW
    query.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.POINTER(_DisplayDevice),
        ctypes.c_uint32,
    ]
    query.restype = ctypes.c_int
    index = 0
    while True:
        record = _DisplayDevice()
        record.size = ctypes.sizeof(record)
        if not query(None, index, ctypes.byref(record), 0):
            return
        if not record.flags & 0x8:  # DISPLAY_DEVICE_MIRRORING_DRIVER
            yield (
                record.identifier,
                record.description,
                record.registry_key.rpartition("\\")[0],
            )
        index += 1


def _windows_inventory(rows: Iterable[tuple[str, str, str]]) -> PlatformInventory:
    devices = []
    seen: set[tuple[str, str]] = set()
    incomplete = False
    for identifier, description, adapter_key in rows:
        match = _PCI_ID.match(identifier)
        if match is None:
            incomplete |= identifier.upper().startswith("PCI\\") or not identifier
            continue
        vendor = _VENDORS.get(match[1].lower())
        # Multiple display heads on one adapter share its hardware ID and key prefix.
        identity = (identifier.casefold(), adapter_key.casefold())
        if vendor and identity not in seen:
            seen.add(identity)
            devices.append(
                PlatformAdapter(
                    vendor=vendor,
                    name=description.strip() or None,
                    pci_device_id=match[2].lower(),
                )
            )
    return _inventory("windows_display", devices, incomplete)


def _inventory(
    source: Literal["windows_display", "linux_pci"],
    devices: list[PlatformAdapter],
    incomplete: bool,
) -> PlatformInventory:
    return PlatformInventory(
        source=source,
        devices=devices,
        status="incomplete" if incomplete else "detected" if devices else "no_devices",
        issue="Some display adapters could not be identified." if incomplete else None,
    )


def _linux_inventory(root: Path) -> PlatformInventory:
    devices = []
    incomplete = False
    for node in sorted(root.iterdir()):
        try:
            pci_class = (node / "class").read_text(encoding="ascii").strip()
            if not re.fullmatch(r"0x[0-9a-fA-F]{6}", pci_class):
                incomplete = True
                continue
            if int(pci_class, 16) >> 16 != 0x03:
                continue
            vendor = _VENDORS.get(
                (node / "vendor")
                .read_text(encoding="ascii")
                .strip()
                .lower()
                .removeprefix("0x")
            )
            if vendor:
                device = (
                    (node / "device")
                    .read_text(encoding="ascii")
                    .strip()
                    .lower()
                    .removeprefix("0x")
                )
                if not re.fullmatch(r"[0-9a-f]{4}", device):
                    incomplete = True
                    device = ""
                devices.append(
                    PlatformAdapter(
                        vendor=vendor, name=None, pci_device_id=device or None
                    )
                )
        except (OSError, UnicodeError):
            incomplete = True
    return _inventory("linux_pci", devices, incomplete)


def discover_platform_adapters() -> PlatformInventory:
    """Inventory AMD/Intel display adapters, independently of compute support."""
    if sys.platform == "win32":
        try:
            return _windows_inventory(_windows_rows())
        except OSError:
            return PlatformInventory(
                source="windows_display",
                status="probe_failed",
                devices=[],
                issue="Windows display enumeration could not start.",
            )
    if sys.platform == "linux":
        try:
            return _linux_inventory(Path("/sys/bus/pci/devices"))
        except OSError:
            return PlatformInventory(
                source="linux_pci",
                status="probe_failed",
                devices=[],
                issue="Linux PCI inventory could not be read.",
            )
    return PlatformInventory(source=None, status="unsupported", devices=[])
