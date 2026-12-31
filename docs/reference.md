# CLI and Python SDK

| Command | Result |
| --- | --- |
| `accelspec --help` / `accelspec --version` | Command options or installed version. |
| `accelspec diagnose [--json] [--verify-gpu]` | Environment and device observations with optional PyTorch and Warp execution checks. |
| `accelspec validate [--json] [--strict] [--verify-gpu \| --manifest FILE]` | Evaluate the current rules against live or saved observations. |
| `accelspec report [--format json\|markdown\|html] [--manifest FILE] [-o FILE]` | Render a live or saved snapshot. Markdown is the default. |
| `accelspec manifest export [--verify-gpu] [-o FILE]` | Capture a schema-versioned JSON manifest. |
| `accelspec manifest compare BEFORE AFTER` | Emit changed values and their paths as JSON. Current available RAM and used VRAM are excluded. |
| `accelspec benchmark --yes [--size 512] [--iterations 10] [--device 0] [--json]` | Run a bounded synthetic workload on the selected PyTorch CUDA device. |

File exports require a new path. Commands emit JSON directly on stdout in JSON modes. Exit code `0` means the command completed, `1` means validation found an incompatibility or failed probe or the requested benchmark could not run, and `2` indicates invalid usage or file input. Strict validation also treats warnings and unknowns as failures. An absent optional package by itself is informational.

## Compatibility findings

| Status | Meaning |
| --- | --- |
| Compatible | A scoped check passed, such as NVIDIA driver enumeration or a verified framework computation. |
| Incompatible | A framework GPU check completed and produced an incorrect result. |
| Warning | An observation was partial or the installed framework reported no visible GPU. |
| Unknown | The evidence cannot establish the result. |
| Unsupported | AccelSpec has no probe for the requested scope. |
| Not installed | No supported package distribution was found in the interpreter. |
| Probe failed | The tool, import, or device query failed. |

The NVIDIA CUDA version describes driver-reported support. The system Toolkit version comes from `nvcc --version` when that compiler is found. Framework-reported build versions describe the inspected package. A framework that enumerates a GPU receives an `unknown` execution finding until an opted-in computation passes. That check uses the first framework-visible GPU and tests a four-element integer operation. [NVIDIA System Management Interface](https://docs.nvidia.com/deploy/nvidia-smi/) · [Warp compatibility guide](https://nvidia.github.io/warp/latest/user_guide/compatibility.html)

## Python SDK

```python
from pathlib import Path

from accelspec import (
    compare_manifests,
    detect_frameworks,
    diagnose,
    discover_gpus,
    generate_manifest,
    generate_report,
    load_manifest,
    validate,
)
from accelspec.schemas import Manifest

snapshot = diagnose(verify_gpu=True)
print(snapshot.gpus.devices)
print(validate(snapshot))
manifest = generate_manifest(snapshot)
Path("environment.html").write_text(generate_report(manifest, "html"), encoding="utf-8")
Path("environment.json").write_text(
    manifest.model_dump_json(indent=2), encoding="utf-8"
)
baseline = load_manifest(Path("environment.json"))
assert compare_manifests(baseline, manifest) == []
schema = Manifest.model_json_schema()

# To run a narrower collection, call discover_gpus() or detect_frameworks().
```

Manifest and diagnostic schemas are exposed through the Pydantic models. Phase 2 writes schema 1.1 and can read schema 1.0 manifests. JSON uses `null` for unavailable fields. Comparisons use JSON Pointer paths and distinguish absent keys from null values. Manifest input is limited to 2 MB. A manifest records observations and cannot recreate an environment on its own.

## Benchmark scope

The workload uses two warm-up multiplications and 1 to 30 timed FP32 square matrix multiplications. CUDA events bracket the timed batch. The worker waits for the end event and checks one output element against the expected value. The three matrices use up to 12 MiB at the 1024 maximum dimension, plus framework and driver overhead. The subprocess timeout is 25 seconds, including startup. Results report GPU-event and synchronized wall-clock mean milliseconds per multiplication, and estimated GFLOP/s from event time. Measurements vary with GPU load, clocks and scheduling. [PyTorch CUDA events](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html)
