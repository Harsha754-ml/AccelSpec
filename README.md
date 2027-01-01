# AccelSpec

AccelSpec inspects the GPU environment behind a machine-learning or scientific workload. It shows which devices the operating system or driver can enumerate, which CUDA tools are present, and what installed Python frameworks can see or execute. Capture a versioned manifest before changing an environment, then compare it with a later snapshot.

## Installation

Install [AccelSpec 0.2.0 from PyPI](https://pypi.org/project/accelspec/0.2.0/) into a Python 3.11 or 3.12 environment:

```console
python -m pip install accelspec==0.2.0
accelspec --version
accelspec diagnose
```

To work from a source checkout, use [uv](https://docs.astral.sh/uv/):

```console
uv sync --locked
uv run accelspec --version
uv run accelspec diagnose
```

Build and install the wheel into a separate Python environment with:

```console
uv build --no-sources
uv pip install --python <interpreter> dist/accelspec-0.2.0-py3-none-any.whl
```

PyTorch, Warp, TensorFlow, and JAX are optional and supplied by the target environment. Install a framework build appropriate for your hardware through its upstream instructions. AccelSpec has no pip extras for ML frameworks. The separate uv dependency groups are `dev` and `docs`.

## CLI

| Command | What it does |
| --- | --- |
| `accelspec diagnose [--json] [--verify-gpu]` | Capture system, GPU, CUDA tooling, and framework observations. |
| `accelspec validate [--strict] [--manifest FILE]` | Evaluate compatibility findings and any explicit workload requirements. |
| `accelspec manifest export -o baseline.json` | Save a versioned JSON snapshot. |
| `accelspec manifest compare baseline.json current.json` | Report stable changes between two snapshots. |
| `accelspec report --manifest baseline.json --format html -o report.html` | Render a self-contained report. JSON and Markdown are also available. |
| `accelspec benchmark --yes --size 512 --iterations 30` | Time a bounded FP32 matmul workload with CUDA-enabled PyTorch. |

Use `uv run accelspec …` in the checkout. To check a different Python environment, install AccelSpec into that environment and use its `accelspec` executable. GPU correctness checks and benchmarks are opt-in.

The development branch adds repeatable workload requirements. Run the preflight in the same Python environment as your workload.

```console
python -m accelspec.cli validate --require-framework pytorch --require-framework warp
python -m accelspec.cli validate --require-gpu pytorch --json
python -m accelspec.cli validate --require-verified-gpu pytorch --verify-gpu
```

See the [requirement flags and exit codes](docs/reference.md#workload-requirements) and the [GitHub Actions examples](docs/development.md#github-actions).

### Reusable workload profiles

Save a profile as `workload.toml` and commit it alongside the workload.

```toml
schema_version = "1.0"
require_framework = ["pytorch"]
require_gpu = ["pytorch"]
```

```console
accelspec validate --profile workload.toml --require-framework warp --json
```

Profile and CLI requirements are combined, and repeated checks run once. For a profile with `require_verified_gpu`, pass `--verify-gpu` to consent to a live check or `--manifest environment.json` to evaluate recorded evidence. See the [profile schema and Python loader](docs/reference.md#workload-profiles) and examples for [CPU preflight](examples/workload-profiles/cpu.toml), [GPU visibility](examples/workload-profiles/gpu-visibility.toml), and [verified GPU execution](examples/workload-profiles/gpu-execution.toml).

## Example from a real diagnostic

The Windows smoke test used an NVIDIA GeForce RTX 4050 Laptop GPU with 6,141 MiB of VRAM, compute capability 8.9, and driver 621.47.

| Observation | Result |
| --- | --- |
| Driver-reported CUDA support | 13.5 |
| System Toolkit version | Unknown. `nvcc` was unavailable in the locations checked. |
| PyTorch 2.11.0+cu128 | CUDA build 12.8. GPU allocation and computation passed. |
| NVIDIA Warp 1.20.1 | CUDA build 13.4. GPU allocation and computation passed. |
| Intel UHD Graphics | Detected by the Windows display inventory. |

The checkout includes the reviewed [JSON](examples/phase2-rtx4050/diagnostics.json), [Markdown](examples/phase2-rtx4050/diagnostics.md), and [offline HTML](examples/phase2-rtx4050/diagnostics.html) examples.

### Benchmark sample

PyTorch FP32 matrix multiplication on the RTX 4050, with two warm-ups and 30 timed iterations per run:

| Matrix | Mean GPU time | Mean wall time | Throughput |
| --- | ---: | ---: | ---: |
| [512 × 512](examples/phase2-rtx4050/benchmark-512.json) | 0.058 ms | 0.061 ms | 4,640 GFLOP/s |
| [1024 × 1024](examples/phase2-rtx4050/benchmark-1024.json) | 0.381 ms | 0.383 ms | 5,643 GFLOP/s |

These figures describe the captured synthetic workloads. Timing varies with GPU clocks, contention, and framework configuration.

## Support and limits

| Area | Status |
| --- | --- |
| Windows NVIDIA driver inventory | Verified on the RTX 4050 Laptop GPU. Multiple-GPU parsing is covered by fixtures. |
| Windows PyTorch and Warp CUDA | GPU execution verified for the builds listed above. |
| Windows Intel display inventory | Experimental. Verified on Intel UHD Graphics. |
| AMD display inventory | Experimental. Tested with fixtures only. |
| Linux | CPU-only CI and experimental PCI inventory. Linux GPU hardware is unverified. |
| TensorFlow and JAX | Framework enumeration probes are available. JAX CPU-only enumeration was verified. CUDA execution remains unverified. |
| AMD and Intel compute, non-CUDA JAX accelerators | Unsupported. |

Driver CUDA support, the system CUDA compiler, and framework build versions are separate observations. A visible device alone leaves GPU execution unknown. A passed execution check covers only the tested device and operation.

## Architecture and privacy

`collectors/` and isolated framework workers gather observations. Pydantic schemas define the SDK and manifest formats. Packaged compatibility rules and explicit workload requirements evaluate those observations. The CLI, JSON, Markdown, and HTML render the same data. Diagnostics run locally. Review reports before sharing because they can describe hardware and software in use.

See the [CLI and SDK reference](docs/reference.md), [contribution guide](CONTRIBUTING.md), [security policy](SECURITY.md), [changelog](CHANGELOG.md), and [release notes](docs/release-notes.md).

## License

[Apache License 2.0](LICENSE)
