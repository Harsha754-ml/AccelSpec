"""Internal subprocess protocol. Never print raw framework exceptions."""

import importlib
import json
import os
import re
import sys
from contextlib import redirect_stderr, redirect_stdout
from tempfile import TemporaryDirectory
from typing import Any

from accelspec.collectors._process import RESULT_PREFIX

_MODULES = {
    "pytorch": "torch",
    "warp": "warp",
    "tensorflow": "tensorflow",
    "jax": "jax",
}


def _version(value: object) -> str | None:
    if isinstance(value, tuple) and all(type(part) is int for part in value):
        value = ".".join(map(str, value))
    if isinstance(value, str) and re.fullmatch(r"[0-9][0-9A-Za-z.+_-]{0,63}", value):
        return value
    return None


def _verify_torch(module: Any) -> bool:
    device = module.device("cuda:0")
    values = module.tensor([1, 2, 3, 4], dtype=module.int32, device=device)
    result = (values * 2 + 1).sum()
    module.cuda.synchronize(device)
    return result.item() == 24


def inspect_framework(name: str, *, verify_gpu: bool = False) -> dict[str, object]:
    if name == "jax":
        # Limit backend initialization to local CUDA and CPU devices.
        platforms = os.environ.get("JAX_PLATFORMS") or "cuda,cpu"
        if not set(platforms.split(",")) <= {"cuda", "cpu"}:
            return {
                "status": "unsupported",
                "issue": "The JAX probe supports local CUDA and CPU backends.",
            }
        os.environ["JAX_PLATFORMS"] = platforms
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        os.environ["JAX_ENABLE_COMPILATION_CACHE"] = "false"
    try:
        module: Any = importlib.import_module(_MODULES[name])
    except Exception:  # noqa: BLE001 -- Optional library imports can raise arbitrary exceptions.
        return {
            "status": "probe_failed",
            "imported": False,
            "issue": "Framework import failed.",
        }

    result: dict[str, object] = {"status": "probed", "imported": True}
    try:
        if name == "pytorch":
            result["runtime_version"] = _version(
                module.version.cuda or module.version.hip
            )
            result["runtime_source"] = (
                "PyTorch CUDA build"
                if module.version.cuda
                else ("PyTorch HIP build" if module.version.hip else None)
            )
            result["gpu_available"] = bool(module.cuda.is_available())
            if verify_gpu and result["gpu_available"]:
                result["gpu_execution"] = (
                    "passed" if _verify_torch(module) else "failed"
                )
        elif name == "warp":
            with TemporaryDirectory(prefix="accelspec-warp-") as cache:
                module.config.quiet = True
                module.config.kernel_cache_dir = cache
                get_toolkit = getattr(module, "get_cuda_toolkit_version", None)
                if get_toolkit is not None:
                    result["runtime_version"] = _version(get_toolkit())
                    result["runtime_source"] = "Warp CUDA build"
                devices = module.get_cuda_devices()
                result["gpu_available"] = bool(devices)
                if verify_gpu and devices:
                    from accelspec._warp_smoke import verify

                    result["gpu_execution"] = (
                        "passed" if verify(devices[0]) else "failed"
                    )
        elif name == "tensorflow":
            build = module.sysconfig.get_build_info()
            result["runtime_version"] = _version(
                build.get("cuda_version") or build.get("rocm_version")
            )
            if result["runtime_version"] is not None:
                result["runtime_source"] = (
                    "TensorFlow CUDA build"
                    if build.get("cuda_version")
                    else "TensorFlow ROCm build"
                )
            result["gpu_available"] = bool(module.config.list_physical_devices("GPU"))
        else:
            try:
                result["gpu_available"] = any(
                    device.platform == "gpu" for device in module.local_devices()
                )
            except RuntimeError as error:
                if "Unknown backend cuda" not in str(error):
                    raise
                result["gpu_available"] = False
    except Exception:  # noqa: BLE001 -- Isolate failures from third-party device APIs.
        issue = (
            "GPU execution check raised an error."
            if verify_gpu and result.get("gpu_available")
            else "Framework device query failed."
        )
        result.update(status="probe_failed", issue=issue)
    return result


def _dispatch() -> dict[str, object]:
    if sys.argv[1] == "benchmark":
        from accelspec.benchmarks import measure_matmul

        os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
        return measure_matmul(*(int(value) for value in sys.argv[2:]))
    return inspect_framework(sys.argv[1], verify_gpu="--verify-gpu" in sys.argv[2:])


def main() -> None:
    os.environ["CUDA_CACHE_DISABLE"] = "1"
    # Retain a dedicated protocol stream and discard native and Python framework logs.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as result_stream:
        with open(os.devnull, "w", encoding="utf-8") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            with redirect_stdout(sink), redirect_stderr(sink):
                result = _dispatch()
        print(RESULT_PREFIX + json.dumps(result, allow_nan=False), file=result_stream)


if __name__ == "__main__":
    main()
