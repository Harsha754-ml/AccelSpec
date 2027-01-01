# CLI and Python SDK

| Command | Result |
| --- | --- |
| `accelspec --help` / `accelspec --version` | Command options or installed version. |
| `accelspec diagnose [--json] [--verify-gpu]` | Environment and device observations with optional PyTorch and Warp execution checks. |
| `accelspec validate [--profile FILE] [--json] [--strict] [--verify-gpu \| --manifest FILE]` | Evaluate compatibility findings and workload requirements against live or saved observations. |
| `accelspec report [--format json\|markdown\|html] [--manifest FILE] [-o FILE]` | Render a live or saved snapshot. Markdown is the default. |
| `accelspec manifest export [--verify-gpu] [-o FILE]` | Capture a schema-versioned JSON manifest. |
| `accelspec manifest compare BEFORE AFTER` | Emit changed values and their paths as JSON. Current available RAM and used VRAM are excluded. |
| `accelspec benchmark --yes [--size 512] [--iterations 10] [--device 0] [--json]` | Run a bounded synthetic workload on the selected PyTorch CUDA device. |

File exports require a new path. Commands emit JSON directly on stdout in JSON modes. Exit code `0` means the command completed successfully. Exit code `1` means validation found an incompatibility, a failed probe or an unmet explicit requirement, or that a requested benchmark could not run. Exit code `2` indicates invalid usage or file input. Validation usage errors go to stderr and leave stdout empty. Strict validation also treats compatibility warnings and unknowns as failures. An absent optional package by itself is informational.

## Workload requirements

| Repeatable flag | Evidence required | Rule identifier |
| --- | --- | --- |
| `--require-framework NAME` | The package was found, imported successfully, and returned a successful probe. GPU visibility may be false or unknown. | `requirement.framework` |
| `--require-gpu NAME` | A successful probe reported at least one visible GPU. | `requirement.gpu` |
| `--require-verified-gpu NAME` | A successful probe reported a visible GPU and a passing GPU correctness check. | `requirement.verified_gpu` |

Use the canonical names `pytorch`, `warp`, `tensorflow`, and `jax`. Verified execution is available for PyTorch and Warp. Live verification requires explicit consent via `--verify-gpu`, which enables the existing checks for both supported frameworks when available. A saved manifest supplies recorded evidence without probing the current machine. An older manifest with no execution field cannot satisfy a verified GPU requirement. A manifest records what its producer observed and has no authenticity guarantee.

```console
accelspec validate --require-framework pytorch
accelspec validate --require-framework pytorch --require-framework warp
accelspec validate --require-gpu pytorch --json
accelspec validate --require-verified-gpu pytorch --verify-gpu
accelspec validate --manifest environment.json --require-verified-gpu pytorch
```

All specified requirements must pass alongside the general compatibility checks. A requirement with missing, ambiguous, or insufficient evidence fails even without `--strict`. A visible GPU satisfies visibility alone. The correctness check covers the tested device and operation.

In JSON mode, requirement results append to the existing `findings` array, with the framework name as `subject`. Each result has status `compatible` or `incompatible`, evidence, and a remediation when it fails. Results are deduplicated by rule and framework and sorted by flag order in the table above, then by framework name. `schema_version` still identifies the manifest format and `rules_version` identifies the packaged general compatibility rules. With no workload requirements, the JSON output is identical for the same observations.

## Workload profiles

Use a UTF-8 TOML file of at most 64 KiB. The profile schema version is independent of the manifest schema. Use the string `schema_version = "1.0"` and any of the following top-level arrays. Omitted or empty arrays contribute no requirements.

```toml
schema_version = "1.0"
require_framework = ["pytorch"]
require_gpu = ["pytorch"]
require_verified_gpu = ["pytorch"]
```

Only the keys shown above are accepted. Arrays use canonical, case-sensitive framework names. The `require_verified_gpu` array accepts `pytorch` and `warp`. Invalid profiles exit with code `2` before any probing. Profiles and explicit flags are additive, with one finding per requirement kind and framework.

```console
accelspec validate --profile workload.toml --verify-gpu
accelspec validate --profile workload.toml --manifest environment.json --json
```

The profile describes required evidence. Live GPU execution still requires `--verify-gpu`. Saved validation checks evidence already in the manifest and rejects `--verify-gpu`.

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

Manifest and diagnostic schemas are exposed through the Pydantic models. AccelSpec writes schema 1.1 and can read schema 1.0 manifests. JSON uses `null` for unavailable fields. Comparisons use JSON Pointer paths and distinguish absent keys from null values. Manifest input is limited to 2 MB. A manifest records observations and cannot recreate an environment on its own.

`evaluate_requirements` accepts a `Diagnosis` or a `Manifest` and returns a list of `Finding` objects. It reads only the environment observations and performs no collection or computation on a GPU. Pass an iterable of canonical names for each desired requirement. Invalid names or unsupported verification requests raise `ValueError`. Call `validate` separately if you also need general compatibility findings.

```python
from pathlib import Path

from accelspec import diagnose, evaluate_requirements, load_manifest

live = evaluate_requirements(diagnose(), require_framework=["pytorch", "warp"])
saved = load_manifest(Path("environment.json"))
verified = evaluate_requirements(saved, require_verified_gpu=["pytorch"])
for finding in [*live, *verified]:
    print(finding.subject, finding.rule, finding.status)
```

`load_profile(Path(...))` returns an immutable `WorkloadProfile` with three tuples of framework names. It raises `ValueError` for invalid profile input and propagates file access errors as `OSError`. Pass its requirement tuples to the evaluator to check recorded observations.

```python
from pathlib import Path

from accelspec import evaluate_requirements, load_manifest, load_profile

profile = load_profile(Path("workload.toml"))
snapshot = load_manifest(Path("environment.json"))
findings = evaluate_requirements(
    snapshot,
    require_framework=profile.require_framework,
    require_gpu=profile.require_gpu,
    require_verified_gpu=profile.require_verified_gpu,
)
```

## Benchmark scope

The workload uses two warm-up multiplications and 1 to 30 timed FP32 square matrix multiplications. CUDA events bracket the timed batch. The worker waits for the end event and checks one output element against the expected value. The three matrices use up to 12 MiB at the 1024 maximum dimension, plus framework and driver overhead. The subprocess timeout is 25 seconds, including startup. Results report GPU-event and synchronized wall-clock mean milliseconds per multiplication, and estimated GFLOP/s from event time. Measurements vary with GPU load, clocks and scheduling. [PyTorch CUDA events](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html)
