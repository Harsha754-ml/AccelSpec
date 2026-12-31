# AccelSpec diagnostics

## Environment

- **AccelSpec version** — 0.2.0
- **Data schema version** — 1.1
- **Rules version** — 1.1
- **OS** — Windows
- **OS version** — 10.0.26300
- **Architecture** — AMD64
- **Logical processors** — 20
- **RAM total bytes** — 16780288000
- **RAM available bytes** — 4791963648
- **Python version** — 3.12.7
- **Python executable** — python.exe
- **Environment** — venv

## GPU inventory

- **NVIDIA collector** — Detected
- **GPU 0** — NVIDIA GeForce RTX 4050 Laptop GPU \| Driver 621.47 \| VRAM MiB (total / used) 6141 / 521 \| Compute capability 8.9

## AMD and Intel display inventory

- **Source** — windows\_display
- **Status** — Detected
- **Intel** — Intel(R) UHD Graphics \| PCI device ID a78b

## CUDA

- **Driver CUDA support** — 13.5
- **Toolkit version** — Unavailable
- **nvcc detected** — No
- **Detection source** — Unavailable

## Frameworks

- **pytorch** — Probed \| Distribution: torch \| Package version: 2.11.0+cu128 \| Imported: Yes \| Runtime version: 12.8 \| Runtime source: PyTorch CUDA build \| GPU available: Yes \| GPU execution: passed
- **warp** — Probed \| Distribution: warp-lang \| Package version: 1.20.1 \| Imported: Yes \| Runtime version: 13.4 \| Runtime source: Warp CUDA build \| GPU available: Yes \| GPU execution: passed
- **tensorflow** — Not installed
- **jax** — Not installed

## Compatibility findings

- **NVIDIA GPU enumeration / Compatible** — The NVIDIA driver management tool enumerated at least one GPU. Rule nvidia.detected. Evidence: collector\_status=detected, gpu\_count=1, issue=Unavailable
- **CUDA compiler and driver evidence / Unknown** — A CUDA compiler was not found in the locations searched. GPU frameworks can provide their own CUDA libraries. Rule cuda.compiler.missing. Evidence: nvcc\_detected=No, toolkit\_version=Unavailable, driver\_cuda\_support=13.5, detection\_source=Unavailable. Next step: Check the toolkit installation only if you need to compile CUDA code.
- **pytorch / Compatible** — The framework allocated GPU memory, ran a small computation and returned the expected result. Rule framework.execution.passed. Evidence: distribution=torch, package\_version=2.11.0+cu128, imported=Yes, runtime\_version=12.8, runtime\_source=PyTorch CUDA build, gpu\_available=Yes, gpu\_execution=passed, issue=Unavailable
- **warp / Compatible** — The framework allocated GPU memory, ran a small computation and returned the expected result. Rule framework.execution.passed. Evidence: distribution=warp-lang, package\_version=1.20.1, imported=Yes, runtime\_version=13.4, runtime\_source=Warp CUDA build, gpu\_available=Yes, gpu\_execution=passed, issue=Unavailable
- **tensorflow / Not installed** — No supported package distribution was found in this Python environment. Rule framework.not\_installed. Evidence: distribution=Unavailable, package\_version=Unavailable, imported=Unavailable, runtime\_version=Unavailable, runtime\_source=Unavailable, gpu\_available=Unavailable, gpu\_execution=Unavailable, issue=Unavailable. Next step: Install a supported build only if you need this framework.
- **jax / Not installed** — No supported package distribution was found in this Python environment. Rule framework.not\_installed. Evidence: distribution=Unavailable, package\_version=Unavailable, imported=Unavailable, runtime\_version=Unavailable, runtime\_source=Unavailable, gpu\_available=Unavailable, gpu\_execution=Unavailable, issue=Unavailable. Next step: Install a supported build only if you need this framework.
- **AMD and Intel display inventory / Unknown** — The operating system reports AMD or Intel display adapters. This does not establish a working compute backend. Rule adapters.detected. Evidence: source=windows\_display, detected\_count=1, issue=Unavailable
