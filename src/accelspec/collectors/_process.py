"""Bounded subprocess execution without publishing raw command errors."""

import json
import os
import shutil
import site
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Probe:
    stdout: str = ""
    issue: str | None = None
    returncode: int | None = None


RESULT_PREFIX = "ACCELSPEC_RESULT "


def worker_command(*arguments: str) -> list[str]:
    """Preserve an enabled Python user site without inheriting cwd or PYTHONPATH."""
    command = [sys.executable, "-I", "-B"]
    user_site = site.getusersitepackages()
    if (
        site.ENABLE_USER_SITE
        and user_site in sys.path
        and Path(user_site).is_absolute()
    ):
        bootstrap = (
            "import runpy, site, sys; "
            "user_site = sys.argv.pop(1); "
            "system_sites = site.getsitepackages(); "
            "position = next((i for i, p in enumerate(sys.path) if p in system_sites), len(sys.path)); "
            "sys.path.insert(position, user_site); "
            "runpy.run_module('accelspec._worker', run_name='__main__', alter_sys=True)"
        )
        return [*command, "-c", bootstrap, user_site, *arguments]
    return [*command, "-m", "accelspec._worker", *arguments]


def find_tool(name: str) -> str | None:
    """Search configured absolute PATH directories without a Windows cwd or PATHEXT lookup."""
    paths = [Path(value.strip('"')) for value in os.get_exec_path() if value]
    absolute = [
        path
        for path in paths
        if path.is_absolute() and not path.drive.startswith("\\\\")
    ]
    if os.name == "nt":
        for directory in absolute:
            executable = directory / f"{name}.exe"
            try:
                if executable.is_file():
                    return str(executable)
            except OSError:
                continue
        return None
    return (
        shutil.which(name, path=os.pathsep.join(map(str, absolute)))
        if absolute
        else None
    )


def worker_payload(probe: Probe) -> dict[str, object] | None:
    """Decode the final result without treating startup logs as findings."""
    if probe.issue:
        return None
    for line in reversed(probe.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            try:
                data = json.loads(line.removeprefix(RESULT_PREFIX))
            except (ValueError, RecursionError):
                return None
            return data if isinstance(data, dict) else None
    return None


def run_probe(
    command: list[str], timeout: int = 10, *, private_worker: bool = False
) -> Probe:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"} if private_worker else None,
        )
    except subprocess.TimeoutExpired:
        return Probe(issue="Probe timed out.")
    except FileNotFoundError:
        return Probe(issue="Executable not found.")
    except PermissionError:
        return Probe(issue="Permission denied when starting the probe.")
    except OSError:
        return Probe(issue="Could not start the probe.")
    if result.returncode:
        return Probe(
            stdout=result.stdout,
            issue=f"Probe exited with code {result.returncode}.",
            returncode=result.returncode,
        )
    return Probe(stdout=result.stdout, returncode=0)
