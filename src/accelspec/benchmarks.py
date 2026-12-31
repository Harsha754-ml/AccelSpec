"""Opt-in, bounded CUDA matrix multiplication microbenchmark."""

import importlib
from importlib import metadata
from time import perf_counter
from typing import Annotated, Literal

from pydantic import Field, ValidationError, model_validator

from accelspec.collectors._process import run_probe, worker_command, worker_payload
from accelspec.schemas import Model, Text

_TIMEOUT = 25


class BenchmarkResult(Model):
    status: Literal["completed", "unavailable", "failed", "out_of_memory"]
    size: Annotated[int, Field(ge=128, le=1024)]
    iterations: Annotated[int, Field(ge=1, le=30)]
    device: Annotated[int, Field(ge=0)]
    workload: Literal["square FP32 matrix multiplication"] = (
        "square FP32 matrix multiplication"
    )
    warmup_iterations: Literal[2] = 2
    timeout_seconds: Literal[25] = 25
    mean_ms: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    gflops: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    wall_mean_ms: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    device_name: Text | None = None
    pytorch_version: Text | None = None
    cuda_build_version: Text | None = None
    timing: Literal["CUDA events"] = "CUDA events"
    issue: Text | None = None

    @model_validator(mode="after")
    def validate_measurements(self) -> "BenchmarkResult":
        values = (self.mean_ms, self.gflops, self.wall_mean_ms)
        if self.status == "completed" and (
            any(value is None for value in values) or self.issue
        ):
            raise ValueError(
                "A completed benchmark requires all measurements and no error."
            )
        if self.status != "completed" and any(value is not None for value in values):
            raise ValueError("An incomplete benchmark must not publish measurements.")
        return self


def run_benchmark(
    *, consent: bool, size: int = 512, iterations: int = 10, device: int = 0
) -> BenchmarkResult:
    """Run the synthetic test in a subprocess with a 25-second timeout."""
    if consent is not True:
        raise ValueError("GPU benchmark requires explicit consent.")
    config = {"size": size, "iterations": iterations, "device": device}
    BenchmarkResult.model_validate({**config, "status": "unavailable"})
    try:
        metadata.version("torch")
    except metadata.PackageNotFoundError:
        return BenchmarkResult(
            status="unavailable",
            size=size,
            iterations=iterations,
            device=device,
            issue="PyTorch is not installed. The benchmark needs a CUDA-enabled PyTorch build.",
        )
    except (OSError, ValueError):
        return BenchmarkResult.model_validate(
            {
                **config,
                "status": "failed",
                "issue": "PyTorch package metadata could not be read.",
            }
        )
    probe = run_probe(
        worker_command("benchmark", str(size), str(iterations), str(device)),
        timeout=_TIMEOUT,
        private_worker=True,
    )
    payload = worker_payload(probe)
    if payload is not None:
        try:
            return BenchmarkResult.model_validate({**payload, **config})
        except ValidationError:
            pass
    return BenchmarkResult(
        status="failed",
        size=size,
        iterations=iterations,
        device=device,
        issue=probe.issue or "The benchmark worker did not return a valid result.",
    )


def measure_matmul(size: int, iterations: int, device: int) -> dict[str, object]:
    """Worker entry point. The three FP32 matrices use at most 12 MiB."""
    BenchmarkResult(
        status="unavailable", size=size, iterations=iterations, device=device
    )
    try:
        torch = importlib.import_module("torch")
    except Exception:  # noqa: BLE001 -- Optional library imports can raise arbitrary exceptions.
        return {"status": "failed", "issue": "PyTorch could not be imported."}
    try:
        if (
            not torch.version.cuda
            or not torch.cuda.is_available()
            or device >= torch.cuda.device_count()
        ):
            return {
                "status": "unavailable",
                "issue": "The requested CUDA device is unavailable to PyTorch.",
            }
        target = torch.device("cuda", device)
        with torch.cuda.device(target), torch.inference_mode():
            torch.set_float32_matmul_precision("highest")
            left = torch.ones((size, size), dtype=torch.float32, device=target)
            right = torch.ones_like(left)
            output = torch.empty_like(left)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            for _ in range(2):
                torch.mm(left, right, out=output)
            torch.cuda.synchronize(target)
            start = perf_counter()
            start_event.record()
            for _ in range(iterations):
                torch.mm(left, right, out=output)
            end_event.record()
            end_event.synchronize()
            wall_ms = (perf_counter() - start) * 1000
            event_ms = start_event.elapsed_time(end_event)
            if not event_ms > 0 or not wall_ms > 0 or output[0, 0].item() != size:
                return {
                    "status": "failed",
                    "issue": "Benchmark timing or output validation failed.",
                }
            return {
                "status": "completed",
                "mean_ms": event_ms / iterations,
                "gflops": 2 * size**3 * iterations / (event_ms * 1e6),
                "wall_mean_ms": wall_ms / iterations,
                "device_name": torch.cuda.get_device_name(target),
                "pytorch_version": str(torch.__version__),
                "cuda_build_version": torch.version.cuda,
            }
    except torch.cuda.OutOfMemoryError:
        return {
            "status": "out_of_memory",
            "issue": "CUDA ran out of memory. Try a smaller matrix size.",
        }
    except Exception:  # noqa: BLE001 -- Device libraries can raise framework-specific exceptions.
        return {
            "status": "failed",
            "issue": "PyTorch could not complete the CUDA workload.",
        }
