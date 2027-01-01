# AccelSpec

AccelSpec captures the GPU and Python environment behind an AI or scientific workload. It connects NVIDIA driver observations, a separate CUDA compiler check, and the GPU devices visible to optional Python frameworks. Capture a JSON manifest before changing your environment and compare it with a later snapshot.

## Quick start

```console
uv sync
uv run accelspec diagnose
uv run accelspec validate
uv run accelspec manifest export -o baseline.json
uv run accelspec report --manifest baseline.json --format html -o report.html
```

Open `report.html` locally. The report includes tables and compatibility evidence and works offline.

Use `accelspec validate --require-framework pytorch` to require a successful PyTorch probe. Save [workload requirements](reference.md#workload-profiles) in a TOML file and pass `--profile workload.toml` to reuse them locally and in CI.

## Example from the Windows smoke test

Selected fields from `accelspec diagnose --json` on the development laptop:

| Observed field | Value |
| --- | --- |
| Windows build | 10.0.26300 |
| Python | 3.12.7 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| Driver | 621.47 |
| GPU memory | 6,141 MiB |
| Compute capability | 8.9 |
| Driver-reported CUDA support | 13.5 |
| CUDA Toolkit version | `null` |
| CUDA compiler detected | `false` |

Validation reported `compatible` for NVIDIA enumeration, `unknown` for compiler and driver evidence, and `not_installed` for all four optional frameworks.

## Hardware and framework support

| Area | Coverage |
| --- | --- |
| Windows NVIDIA inventory | **Verified** on an RTX 4050 Laptop GPU. Multi-GPU parsing is tested with fixtures. |
| Windows Intel display inventory | **Verified experimentally** on Intel UHD Graphics. Intel compute validation is **unsupported**. |
| Windows AMD display inventory | **Experimental**, covered by fixtures. AMD hardware is **untested** and AMD compute validation is **unsupported**. |
| Linux | OS and PCI inventory are implemented. AMD and Intel PCI inventory is **experimental**, exercised with fixtures. Linux GPU hardware is **untested**. |
| PyTorch and Warp on Windows/CUDA | **Verified** for PyTorch 2.11.0+cu128 and Warp 1.20.1 on the RTX 4050. Both passed allocation and computation checks. |
| TensorFlow and JAX | Enumeration probes are implemented. JAX 0.10.0 CPU-only enumeration was **verified** on Windows. Installed CUDA paths are **untested**. JAX ROCm, TPU and distributed configurations are **unsupported**. |
| Benchmark | **Verified** for bounded PyTorch CUDA FP32 matmul at sizes 512 and 1024 on the RTX 4050. |

Windows display inventory uses the current session. Linux inventory reads PCI display-class functions. Driver versions, VRAM, and compute availability are outside the AMD and Intel inventory's scope. [Windows EnumDisplayDevicesW](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-enumdisplaydevicesw) · [Linux PCI sysfs](https://docs.kernel.org/PCI/sysfs-pci.html)

## Privacy

AccelSpec does not request administrator privileges, change system settings or drivers, make its own network requests during diagnosis, or send telemetry. It does not collect host names, user names, credentials, GPU UUIDs, or full executable paths. The diagnostics record a standard Python executable basename when available. Raw command output and framework exception strings are omitted from exports. Recognized paths, email addresses, and credential assignments in text fields are redacted.

Optional frameworks are trusted local installed code. A subprocess and timeout isolate failures and discard logs. Frameworks can have their own cache or network behavior. AccelSpec uses a temporary Warp kernel cache for its checks and disables persistent CUDA JIT caching within the worker. Reports are written locally at your request.
