# AccelSpec 0.3.0 release notes

AccelSpec 0.3.0 lets a workload require a successful framework probe, a visible GPU, or a passed GPU correctness check. Use repeatable CLI flags for one-off checks or commit a TOML profile for shared preflight checks on developer machines and in CI.

## Workload validation

```console
accelspec validate --require-framework pytorch --require-framework warp
accelspec validate --require-gpu pytorch --json
accelspec validate --require-verified-gpu pytorch --verify-gpu
```

The Python SDK exposes the same evaluator as `accelspec.evaluate_requirements`. GPU visibility and execution are separate checks. PyTorch and NVIDIA Warp support bounded correctness checks. Live execution requires `--verify-gpu`. With `--manifest`, validation reads recorded evidence without starting a new workload.

## Reusable TOML profiles

```toml
schema_version = "1.0"
require_framework = ["pytorch"]
require_gpu = ["pytorch"]
```

Save this as `workload.toml` and run `accelspec validate --profile workload.toml`. Profiles also support `require_verified_gpu`. Profile and CLI entries combine with one result per requirement kind and framework. Load profiles from Python with `accelspec.load_profile`. The loader accepts up to 64 KiB of UTF-8 TOML and validates the schema before any probes run.

## GitHub Actions and NVIDIA inventory

The [GitHub Actions examples](https://github.com/Harsha754-ml/AccelSpec/blob/v0.3.0/docs/development.md#github-actions) use profiles for CPU-only hosted and self-hosted GPU runners. They check the workload's Python environment and show how to upload diagnostic evidence as workflow artifacts.

NVIDIA inventory now preserves CSV rows with quoted GPU names that contain commas when a delimiter is followed by spaces. A multiple-GPU regression fixture covers the case.

## Compatibility and limits

Existing validation without workload requirements keeps its behavior. Validation returns `0` for success, `1` for a failed check or unmet requirement, and `2` for invalid input or missing consent. `--strict` continues to fail on general compatibility warnings and unknowns. Manifest schemas 1.0 and 1.1 remain readable.

The wheel and source distribution are tested on Windows and Ubuntu with Python 3.11 and 3.12. See the [support matrix](https://github.com/Harsha754-ml/AccelSpec/blob/v0.3.0/README.md#support-and-limits) for hardware coverage.
